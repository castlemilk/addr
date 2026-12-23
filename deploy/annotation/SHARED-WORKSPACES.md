# Shared Fieldwork service

The shared mode gives each ordinary Firebase Google or email/password account
one personal workspace. Existing owner data stays in the original tables with
the same IDs, revisions and change feeds. A signed-in user can also create an
empty team or join one through its owner. Team changes in this checkout were
tested locally. Check the deployed workspace receipt before using them on a hosted service.

## Work together

1. Sign in and open **Workspaces**. Each member signs in once to create their own account and can copy their Fieldwork account ID. The owner chooses **Create a team**, enters a team name and an assignment name, then chooses **Create and open**.
2. In the new team open **Add a member**. Enter the account ID, a unique assignment name and a role. Check them before granting access. Every member can read the team's projects, images, evidence, histories and exports. Adding a member sends no email.
3. Other members choose **Refresh access** and open the team. Check the workspace and role in the header. **My workspace** returns to the original private records. The selection belongs to one tab. A change of signed-in identity clears it.
4. For property work, open **Property data** and import a complete addr record. Assign a check to a current editor, reviewer or owner. Refresh the member list if the roster changes. Removing a member preserves previous assignments and reserves their name. Reassign unfinished checks as needed.
5. An owner can save a changed role or confirm removal. **Access history** records the actor, member, old and new roles, timestamp and team revision. A concurrent change requires a refresh.

| Role | Permitted work |
| --- | --- |
| Viewer | Read the team workspace, including its images and exports |
| Editor | Also create ordinary projects, upload evidence, plan and record observations, and edit unfinished image and map items |
| Reviewer | Also review protected work and approve, send back, reject, reopen and manage applications of approved property corrections |
| Owner | Also manage access, project settings and labels, and delete documents |

Standalone team imports stay in that team. The optional loopback addr property reader is a separate connection. Approving a team check does not publish it to a local or public addr service. Externally distributed exports cannot be recalled by revoking access.

## Boundaries

The edge verifies signed Firebase identity against the configured project. It
then signs a short-lived assertion bound to the final request method, path,
query and body. The backend verifies this with a dedicated first-party bridge
key, resolves the UID through a persisted workspace registry, and uses separate
PostgreSQL schemas. The bridge key is distinct from the legacy owner credential.
It never appears in an OAuth grant, client tool input or result.

The Connect methods `ListTeams`, `CreateTeam` and `SetTeamMember` use the same
Struct envelopes as other annotation operations. A client can send a selected
`X-Fieldwork-Team` ID with its Firebase credential. The edge signs the exact
team in the assertion. Go verifies the match, requires current membership and
selects the workspace. A missing or mismatched identity fails closed.
The legacy token and MCP cannot select a team. Document IDs and metadata cannot
select a workspace.

Each team has a separate namespace. Lists, counts, references, uploads,
tombstones, change feeds and exports use that same store. Membership changes
require the current team revision. Document writes recheck membership and role
inside the transaction that commits the document. PostgreSQL holds a shared lock
on the membership and team until commit. The asset handler requests an
authenticated workspace receipt for each operation, requires the matching team
and restricts viewers to reads. R2 keys use a private workspace prefix.

The legacy workspace token keeps access only to the original workspace. The
configured, verified Google owner can claim that workspace once. A password
account using the same email cannot claim it, and another UID cannot claim it
again. Other accounts start with empty workspaces.

Public OAuth uses `/oauth/authorize`, normal service sign-in, browser-bound
single-use consent, PKCE and `fieldwork:read` only. Each exchange and renewal
checks the signed service identity and matching refresh credential. The existing
Access-owner `/authorize` route and its grants remain compatible. New grants
forward their own user identity; they never borrow the owner's workspace token.
Read connections cannot expose editing or human-approval authority.

Browser drafts use the authenticated workspace receipt. Switching identity
reloads the editor, dropping old state and pending requests; a new user's draft
lookup never falls back to an old unscoped owner draft. Original owner/local
draft keys remain available only in the original workspace mode.

## Staged release

1. Preserve the existing database, R2 bucket, OAuth KV and Worker secrets. Take
   an access-restricted database backup before enabling shared mode. Never put
   backups, tokens or reviewer passwords in the repository or public upload.
2. Deploy the tested backend, editor and gateway with shared mode disabled.
   Recheck the original owner's editor, images, MCP and existing OAuth renewal.
3. Configure a new random `FIELDWORK_IDENTITY_BRIDGE_KEY` of at least 32 bytes
   on the editor Worker/container. It must differ from `ANNOTATION_TOKEN`.
   Keep `ANNOTATION_TOKEN` and existing OAuth KV unchanged.
4. Set `FIELDWORK_LEGACY_OWNER_EMAIL` to the existing verified Google owner on
   the editor. Enable normal email/password in the existing Firebase project;
   retain its existing Google provider and authorized domains.
5. Configure the gateway's public `FIREBASE_PROJECT_ID` and its Firebase web
   `FIREBASE_API_KEY`. The key is web configuration, not a user/admin credential.
6. Enable `FIELDWORK_SHARED_WORKSPACES=true` on both editor and gateway only
   after the deployed backend and new frontend are present. A running Container keeps its startup environment: activate with a new backend image rollout, then verify the live GetInfo workspace receipt before approving grants. Do not broaden the
   old owner-only Access policy: the new public authorization path is separate.
7. Use two new ordinary accounts and synthetic records to verify lists/counts,
   known foreign IDs, writes, exports, change feeds and image GET/HEAD/PUT. Verify
   the owner still sees the original workspace, then test a fresh native read
   grant, renewal and revocation before recording the public review demo.

Core document schema version remains 1. Shared mode adds the team, member and
access event tables to the workspace registry at startup. Workspace document
tables are created transactionally. Do not
disable shared mode after users are onboarded without a maintenance plan: users
would lose access to their private workspaces. Never remap their identities onto
the old workspace as a fallback. Workspace data and private blobs need explicit
retention/deletion handling when servicing account-deletion requests; deleting a
Firebase login alone does not remove these records.

## Verification

Run `task verify:fieldwork-teams` from the repository root for a local browser
journey. The test uses an in-memory Vite build, a synthetic sign-in SDK, real
signed requests, the Go membership checks and a disposable SQLite database.
It exercises assignment, review, revocation during an edit, draft isolation and
recovery. It also checks the member list on a phone-sized screen. No hosted account or credential is needed.

The MCP gateway stores each new OAuth grant in the SQLite-backed
`OAUTH_GRANTS` Durable Object. Grant, access token and encrypted refresh-retry
response commit together; identical refresh retries within five minutes return
the same credentials until their successor is used. Reuse of an unexpired
retired token afterward or after the retry window revokes the connection; an
unrecognised token cannot revoke it. `OAUTH_KV`
retains client registration, browser state and a grant-management index. Preserve both bindings and the Durable Object
namespace across deployments.

Existing MCP connections must reconnect at their next refresh after this
migration; access tokens remain valid until expiry or revocation. Importing an
old KV grant could restore a revoked connection. Reverting to a gateway from
before the migration requires connections created afterward to reconnect too.
The editor and legacy workspace-token clients use separate authentication.

Run `go test -race ./internal/annotation/...`, the annotation browser session
tests, `npm run build:annotations`, and `npm test`/`npm run typecheck` in this
directory. Set `ANNOTATION_TEST_DATABASE_URL` only to a disposable direct
PostgreSQL database. The PostgreSQL integration tests isolate and clean their
test schemas. The hosted boundary test additionally needs
`FIELDWORK_TEST_BACKEND_URL` pointing to a disposable loopback backend with the
documented synthetic fixture keys. CI starts that backend and PostgreSQL 18.

The runtime tests use locally signed Firebase fixtures and a real PostgreSQL
backend/R2 runtime, not a production Google or Cloudflare account. Successful
source tests do not establish production deployment, native tool exposure or
public submission.
