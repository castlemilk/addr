package annotation

import (
	"context"
	"database/sql"
	"errors"
	"slices"
	"strings"
)

// A reviewer can return a property observation to the person who should change
// it. The check stays in_review, so nothing about its stored form is new: this
// tag is the marker, and the review notes hold the reason. The server sets and
// clears it here. It goes when the observation changes or a decision is made.
const sentBackTag = "review:sent-back"

func isSentBackTag(tag string) bool { return strings.EqualFold(strings.TrimSpace(tag), sentBackTag) }

func sentBack(item *Item) bool {
	return item.Adapter == "addr-fact" && item.Status == "in_review" && slices.ContainsFunc(item.Tags, isSentBackTag)
}

func (s *SQLStore) checkSendBack(ctx context.Context, tx *sql.Tx, old, item *Item) error {
	// A separate assessment never alters the check it is attached to.
	if item.Adapter != "addr-fact" || ctx.Value(agentReviewWriteKey{}) == true {
		return nil
	}
	was, now := sentBack(old), sentBack(item)
	ws, _ := ctx.Value(workspaceKey{}).(Workspace)
	changed := !sameJSON(old.Metadata, item.Metadata) || !sameJSON(old.Annotations, item.Annotations)
	if was && (changed || item.Status != "in_review") {
		item.Tags = slices.DeleteFunc(item.Tags, isSentBackTag)
		return nil
	}
	if was && !now && ws.Role == roleEditor {
		return invalid("change the reading, its evidence or its drawing to answer the reviewer, then save it for review")
	}
	if was || !now {
		return nil
	}
	if ws.Role == roleEditor {
		return errTeamPermission
	}
	if old.Revision == 0 || old.Metadata["action"] == "plan" || old.Status == "in_review" && changed {
		return invalid("save the observation first, then send back the saved revision")
	}
	// Reopening an applied correction rolls it back. That stays its own step.
	if old.Status != "in_review" {
		return invalid("reopen the review before sending this check back")
	}
	if item.Metadata["independent"] == true {
		return invalid("a held-out measurement can't be sent back for a change. Reject it or record a new observation")
	}
	if strings.TrimSpace(item.Notes) == "" {
		return invalid("say what needs to change in the review notes")
	}
	if ws.Role == "" {
		return nil
	}
	// checkTeamItem accepts a former member's name on a check that already had it.
	// Work handed back needs someone who can still do it.
	var name, role string
	for _, tag := range item.Tags {
		if value, ok := strings.CutPrefix(tag, "owner:"); ok {
			name = value
		}
	}
	err := tx.QueryRowContext(ctx, "SELECT role FROM fieldwork_members WHERE team_id=$1 AND name=$2", ws.ID, name).Scan(&role)
	if errors.Is(err, sql.ErrNoRows) || (err == nil && role != roleOwner && role != roleReviewer && role != roleEditor) {
		return invalid("choose a current team editor, reviewer or owner to send this check to")
	}
	return err
}
