package annotation

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"regexp"
	"strings"
	"time"
)

// A team has its own empty document namespace. Neither the existing owner's
// namespace nor a personal workspace can be a membership target.
const TeamHeader = "X-Fieldwork-Team"

var teamPattern = regexp.MustCompile(`^team_[a-f0-9]{32}$`)
var errTeamPermission = errors.New("this team action requires current membership and sufficient permissions")

const (
	roleOwner    = "owner"
	roleReviewer = "reviewer"
	roleEditor   = "editor"
	roleViewer   = "viewer"
)

func activeRole(role string) bool {
	switch role {
	case roleOwner, roleReviewer, roleEditor, roleViewer:
		return true
	default:
		return false
	}
}

func (w *Workspaces) installTeams(ctx context.Context) error {
	for _, query := range []string{
		`CREATE TABLE IF NOT EXISTS fieldwork_teams (
			id TEXT PRIMARY KEY, owner_uid TEXT NOT NULL REFERENCES fieldwork_workspaces(owner_uid),
			name TEXT NOT NULL, name_key TEXT NOT NULL, namespace TEXT NOT NULL UNIQUE, revision BIGINT NOT NULL,
			UNIQUE(owner_uid,name_key))`,
		`CREATE TABLE IF NOT EXISTS fieldwork_members (
			team_id TEXT NOT NULL REFERENCES fieldwork_teams(id), uid TEXT NOT NULL REFERENCES fieldwork_workspaces(owner_uid),
			name TEXT NOT NULL, name_key TEXT NOT NULL, role TEXT NOT NULL,
			PRIMARY KEY(team_id,uid), UNIQUE(team_id,name_key))`,
		`CREATE INDEX IF NOT EXISTS fieldwork_member_teams ON fieldwork_members(uid,role)`,
		`CREATE TABLE IF NOT EXISTS fieldwork_team_events (
			team_id TEXT NOT NULL REFERENCES fieldwork_teams(id), revision BIGINT NOT NULL, actor TEXT NOT NULL, at_time TEXT NOT NULL,
			member TEXT NOT NULL, name TEXT NOT NULL, previous_role TEXT NOT NULL, next_role TEXT NOT NULL,
			PRIMARY KEY(team_id,revision))`,
	} {
		if _, err := w.root.db.ExecContext(ctx, query); err != nil {
			return err
		}
	}
	return nil
}

func (w *Workspaces) resolveTeam(ctx context.Context, uid, team string) (Workspace, error) {
	if !teamPattern.MatchString(team) || uid == "" {
		return Workspace{}, errTeamPermission
	}
	var result Workspace
	var namespace string
	err := w.root.db.QueryRowContext(ctx, `SELECT t.id,t.name,t.namespace,m.role FROM fieldwork_teams t
		JOIN fieldwork_members m ON m.team_id=t.id WHERE t.id=$1 AND m.uid=$2`, team, uid).Scan(&result.ID, &result.Name, &namespace, &result.Role)
	if errors.Is(err, sql.ErrNoRows) {
		return Workspace{}, errTeamPermission
	}
	if err != nil {
		return Workspace{}, err
	}
	if !activeRole(result.Role) || !namespacePattern.MatchString(namespace) || namespace != "fw_"+strings.TrimPrefix(team, "team_") {
		return Workspace{}, errTeamPermission
	}
	result.Teams = true
	result.uid = uid
	result.registry = w
	result.store = &SQLStore{db: w.root.db, driver: w.root.driver, adapters: w.root.adapters, namespace: namespace}
	return result, nil
}

func teamOperation(ctx context.Context, method string, data Object) (Object, error) {
	ws, _ := ctx.Value(workspaceKey{}).(Workspace)
	if !ws.Teams || ws.registry == nil || ws.uid == "" || actor(ctx) != "user:"+ws.uid {
		return nil, errTeamPermission
	}
	switch method {
	case "CreateTeam":
		return ws.createTeam(ctx, data)
	case "SetTeamMember":
		return ws.setMember(ctx, data)
	case "ListTeams":
		return ws.listTeams(ctx, data)
	default:
		return nil, errTeamPermission
	}
}

func teamName(value string) (string, error) {
	value = strings.Join(strings.Fields(value), " ")
	if err := checkText("name", value, 1, 60); err != nil {
		return "", err
	}
	if strings.ContainsAny(value, "\x00\r\n") {
		return "", invalid("choose a single line name")
	}
	return value, nil
}

func recordTeamEvent(ctx context.Context, tx *sql.Tx, id string, revision int64, member, name, old, role string) error {
	_, err := tx.ExecContext(ctx, `INSERT INTO fieldwork_team_events
		(team_id,revision,actor,at_time,member,name,previous_role,next_role) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
		id, revision, actor(ctx), time.Now().UTC().Format(time.RFC3339Nano), member, name, old, role)
	return err
}

func (ws Workspace) createTeam(ctx context.Context, data Object) (Object, error) {
	var req struct{ Name, MemberName string }
	if err := decodeObject(data, &req); err != nil {
		return nil, err
	}
	name, err := teamName(req.Name)
	if err != nil {
		return nil, err
	}
	member, err := teamName(req.MemberName)
	if err != nil {
		return nil, err
	}
	var seed [16]byte
	if _, err = rand.Read(seed[:]); err != nil {
		return nil, err
	}
	suffix := hex.EncodeToString(seed[:])
	id, namespace := "team_"+suffix, "fw_"+suffix
	tx, err := ws.registry.root.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	// Record creation and the initial audit event commit with the namespace.
	res, err := tx.ExecContext(ctx, `INSERT INTO fieldwork_teams (id,owner_uid,name,name_key,namespace,revision)
		VALUES ($1,$2,$3,$4,$5,1) ON CONFLICT(owner_uid,name_key) DO NOTHING`, id, ws.uid, name, strings.ToLower(name), namespace)
	if err != nil {
		return nil, err
	}
	if n, err := res.RowsAffected(); err != nil {
		return nil, err
	} else if n != 1 {
		return nil, invalid("you already own a team with this name")
	}
	if err = ws.registry.createTables(ctx, tx, namespace); err != nil {
		return nil, err
	}
	if _, err = tx.ExecContext(ctx, `INSERT INTO fieldwork_members(team_id,uid,name,name_key,role)
		VALUES($1,$2,$3,$4,$5)`, id, ws.uid, member, strings.ToLower(member), roleOwner); err != nil {
		return nil, err
	}
	if err = recordTeamEvent(ctx, tx, id, 1, ws.uid, member, "", roleOwner); err != nil {
		return nil, err
	}
	if err = tx.Commit(); err != nil {
		return nil, err
	}
	return Object{"id": id, "name": name, "role": roleOwner, "revision": 1}, nil
}

func (ws Workspace) setMember(ctx context.Context, data Object) (Object, error) {
	var req struct {
		TeamID, UID, Name, Role string
		ExpectedRevision        int64
	}
	if err := decodeObject(data, &req); err != nil {
		return nil, err
	}
	if ws.Role != roleOwner || req.TeamID != ws.ID {
		return nil, errTeamPermission
	}
	if req.ExpectedRevision < 1 || req.ExpectedRevision >= MaxSafeInteger {
		return nil, invalid("use the current team revision")
	}
	req.UID = strings.TrimSpace(req.UID)
	if req.UID == "" || req.UID == ws.uid || len(req.UID) > 128 {
		return nil, invalid("choose another signed-in account")
	}
	if req.Role == roleOwner || (req.Role != "removed" && !activeRole(req.Role)) {
		return nil, invalid("choose viewer, editor, reviewer or removed")
	}
	tx, err := ws.registry.root.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	// Updating the team revision locks membership changes and prevents two
	// administration screens from accidentally reinstating or promoting a user.
	var revision int64
	err = tx.QueryRowContext(ctx, `UPDATE fieldwork_teams SET revision=revision+1
		WHERE id=$1 AND owner_uid=$2 AND revision=$3 RETURNING revision`, ws.ID, ws.uid, req.ExpectedRevision).Scan(&revision)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrConflict
	}
	if err != nil {
		return nil, err
	}
	var old, name string
	err = tx.QueryRowContext(ctx, `SELECT role,name FROM fieldwork_members WHERE team_id=$1 AND uid=$2`, ws.ID, req.UID).Scan(&old, &name)
	if errors.Is(err, sql.ErrNoRows) {
		if req.Role == "removed" {
			return nil, invalid("choose a current team member")
		}
		name, err = teamName(req.Name)
		if err != nil {
			return nil, err
		}
		res, err := tx.ExecContext(ctx, `INSERT INTO fieldwork_members (team_id,uid,name,name_key,role)
			SELECT $1,owner_uid,$3,$4,$5 FROM fieldwork_workspaces WHERE owner_uid=$2
			ON CONFLICT(team_id,name_key) DO NOTHING`, ws.ID, req.UID, name, strings.ToLower(name), req.Role)
		if err != nil {
			return nil, err
		}
		if n, err := res.RowsAffected(); err != nil {
			return nil, err
		} else if n != 1 {
			return nil, invalid("check the Fieldwork account ID and choose an unused name. The account must have signed in before")
		}
	} else if err != nil {
		return nil, err
	} else {
		if old == roleOwner || old == req.Role || (req.Name != "" && req.Name != name) {
			return nil, invalid("change only the role of the existing member. Names stay attached to their original assignments")
		}
		if _, err = tx.ExecContext(ctx, "UPDATE fieldwork_members SET role=$3 WHERE team_id=$1 AND uid=$2", ws.ID, req.UID, req.Role); err != nil {
			return nil, err
		}
	}
	if err = recordTeamEvent(ctx, tx, ws.ID, revision, req.UID, name, old, req.Role); err != nil {
		return nil, err
	}
	if err = tx.Commit(); err != nil {
		return nil, err
	}
	return Object{"id": ws.ID, "revision": revision, "role": req.Role}, nil
}

func (ws Workspace) listTeams(ctx context.Context, data Object) (Object, error) {
	var req struct{ BeforeRevision int64 }
	if err := decodeObject(data, &req); err != nil {
		return nil, err
	}
	if req.BeforeRevision < 0 || req.BeforeRevision > MaxSafeInteger {
		return nil, invalid("use a valid team event cursor")
	}
	options := &sql.TxOptions{ReadOnly: true}
	if ws.registry.root.driver == "postgres" {
		options.Isolation = sql.LevelRepeatableRead
	}
	tx, err := ws.registry.root.db.BeginTx(ctx, options)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	teams := []Object{}
	rows, err := tx.QueryContext(ctx, `SELECT t.id,t.name,t.revision,m.role,m.name FROM fieldwork_teams t
		JOIN fieldwork_members m ON t.id=m.team_id WHERE m.uid=$1 ORDER BY t.name_key,t.id`, ws.uid)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	current := ws.Role == ""
	for rows.Next() {
		var id, name, role, member string
		var revision int64
		if err = rows.Scan(&id, &name, &revision, &role, &member); err != nil {
			return nil, err
		}
		if !activeRole(role) {
			continue
		}
		if id == ws.ID && role == ws.Role {
			current = true
		}
		teams = append(teams, Object{"id": id, "name": name, "role": role, "revision": revision, "memberName": member})
	}
	if err = rows.Err(); err != nil {
		return nil, err
	}
	if !current {
		return nil, errTeamPermission
	}
	result := Object{"teams": teams, "members": []Object{}, "events": []Object{}}
	if ws.Role != "" {
		if err = ws.teamDetails(ctx, tx, req.BeforeRevision, result); err != nil {
			return nil, err
		}
	}
	if err = tx.Commit(); err != nil {
		return nil, err
	}
	return objectOf(result)
}

func (ws Workspace) teamDetails(ctx context.Context, tx *sql.Tx, before int64, result Object) error {
	members := []Object{}
	rows, err := tx.QueryContext(ctx, "SELECT uid,name,role FROM fieldwork_members WHERE team_id=$1 ORDER BY name_key", ws.ID)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var uid, name, role string
		if err = rows.Scan(&uid, &name, &role); err != nil {
			return err
		}
		if !activeRole(role) && ws.Role != roleOwner {
			continue
		}
		member := Object{"name": name, "role": role}
		if ws.Role == roleOwner {
			member["uid"] = uid
		}
		members = append(members, member)
	}
	if err = rows.Err(); err != nil {
		return err
	}
	result["members"] = members
	if ws.Role != roleOwner {
		return nil
	}
	if before == 0 {
		before = MaxSafeInteger
	}
	history, err := tx.QueryContext(ctx, `SELECT revision,actor,at_time,member,name,previous_role,next_role
		FROM fieldwork_team_events WHERE team_id=$1 AND revision<$2 ORDER BY revision DESC LIMIT 51`, ws.ID, before)
	if err != nil {
		return err
	}
	defer history.Close()
	events := []Object{}
	for history.Next() {
		if len(events) == 50 {
			result["beforeRevision"] = events[49]["revision"]
			break
		}
		var revision int64
		var who, when, uid, name, old, next string
		if err = history.Scan(&revision, &who, &when, &uid, &name, &old, &next); err != nil {
			return err
		}
		events = append(events, Object{"revision": revision, "actor": who, "timestamp": when, "uid": uid, "name": name, "previous": old, "role": next})
	}
	result["events"] = events
	return history.Err()
}

// nameActors gives each change in a team its member's name. Only the owner sees
// account IDs, or the name of someone who has left, as in the list of members.
func nameActors(ctx context.Context, changes []Change) error {
	ws, _ := ctx.Value(workspaceKey{}).(Workspace)
	if ws.Role == "" || ws.registry == nil || len(changes) == 0 {
		return nil
	}
	rows, err := ws.registry.root.db.QueryContext(ctx, "SELECT uid,name,role FROM fieldwork_members WHERE team_id=$1", ws.ID)
	if err != nil {
		return err
	}
	defer rows.Close()
	names := map[string]string{}
	for rows.Next() {
		var uid, name, role string
		if err = rows.Scan(&uid, &name, &role); err != nil {
			return err
		}
		if activeRole(role) || ws.Role == roleOwner {
			names["user:"+uid] = name
		}
	}
	if err = rows.Err(); err != nil {
		return err
	}
	for i := range changes {
		if !strings.HasPrefix(changes[i].Actor, "user:") {
			continue
		}
		name := names[changes[i].Actor]
		if name == "" {
			name = "A former member"
		}
		changes[i].ActorName = name
		if ws.Role != roleOwner {
			changes[i].Actor = name
		}
	}
	return nil
}

// Authenticate each request and repeat the membership check in the very
// transaction that changes documents. In PostgreSQL hold a share lock on the
// team until commit. SQLite has already locked the write clock.
func (s *SQLStore) checkTeamWrite(ctx context.Context, tx *sql.Tx) error {
	ws, _ := ctx.Value(workspaceKey{}).(Workspace)
	if ws.Role == "" {
		return nil
	}
	if ws.store != s || ws.uid == "" || !activeRole(ws.Role) || ws.Role == roleViewer {
		return errTeamPermission
	}
	query := `SELECT m.role FROM fieldwork_members m JOIN fieldwork_teams t ON t.id=m.team_id WHERE m.team_id=$1 AND m.uid=$2`
	if s.driver == "postgres" {
		query += " FOR SHARE OF t, m"
	}
	var role string
	err := tx.QueryRowContext(ctx, query, ws.ID, ws.uid).Scan(&role)
	if errors.Is(err, sql.ErrNoRows) || (err == nil && role != ws.Role) {
		return errTeamPermission
	}
	return err
}

func checkTeamItem(ctx context.Context, tx *sql.Tx, old, item *Item) error {
	ws, _ := ctx.Value(workspaceKey{}).(Workspace)
	if ws.Role == "" {
		return nil
	}
	if ws.Role == roleEditor {
		// Capture is limited to ordinary annotations and observations. A
		// review queue, imported decisions and completed checks stay protected.
		if strings.HasSuffix(item.ProjectID, "-review") || ctx.Value(agentReviewWriteKey{}) == true ||
			(!isFact(item.Adapter) && item.Adapter != "image" && item.Adapter != "map") ||
			(old.Status == "approved" || old.Status == "rejected") ||
			(item.Status != "unreviewed" && item.Status != "in_review") || item.Metadata["application"] != nil {
			return errTeamPermission
		}
	}
	if !isFact(item.Adapter) {
		return nil
	}
	assignee := func(tags []string) string {
		for _, tag := range tags {
			if value, ok := strings.CutPrefix(tag, "owner:"); ok {
				return value
			}
		}
		return ""
	}
	name := assignee(item.Tags)
	if name == "" || name == assignee(old.Tags) {
		return nil
	}
	var role string
	err := tx.QueryRowContext(ctx, "SELECT role FROM fieldwork_members WHERE team_id=$1 AND name=$2", ws.ID, name).Scan(&role)
	if errors.Is(err, sql.ErrNoRows) || (err == nil && role != roleOwner && role != roleReviewer && role != roleEditor) {
		return invalid("assign this check to a current team editor, reviewer or owner")
	}
	return err
}
