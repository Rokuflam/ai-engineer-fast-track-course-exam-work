-- Dynamic parking data. Everything here changes over time or must be exact, so it lives in
-- SQL rather than the vector store: availability moves minute to minute, and prices and hours
-- must be quoted verbatim, not paraphrased from an embedding match.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS parking_lots (
    code            TEXT PRIMARY KEY,
    name            TEXT    NOT NULL,
    address         TEXT    NOT NULL,
    latitude        REAL    NOT NULL,
    longitude       REAL    NOT NULL,
    total_spaces    INTEGER NOT NULL,
    height_limit_m  REAL,
    is_covered      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS availability (
    lot_code             TEXT PRIMARY KEY REFERENCES parking_lots(code) ON DELETE CASCADE,
    available_spaces     INTEGER NOT NULL,
    accessible_available INTEGER NOT NULL DEFAULT 0,
    ev_available         INTEGER NOT NULL DEFAULT 0,
    updated_at           TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS opening_hours (
    lot_code    TEXT    NOT NULL REFERENCES parking_lots(code) ON DELETE CASCADE,
    day_of_week INTEGER NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),  -- 0 = Monday
    opens       TEXT,
    closes      TEXT,
    is_24h      INTEGER NOT NULL DEFAULT 0,
    is_closed   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (lot_code, day_of_week)
);

CREATE TABLE IF NOT EXISTS tariffs (
    lot_code    TEXT NOT NULL REFERENCES parking_lots(code) ON DELETE CASCADE,
    tariff_type TEXT NOT NULL,   -- hourly | daily_max | evening | weekly
    amount      REAL NOT NULL,
    currency    TEXT NOT NULL DEFAULT 'GBP',
    notes       TEXT,
    PRIMARY KEY (lot_code, tariff_type)
);

CREATE TABLE IF NOT EXISTS reservations (
    reference     TEXT PRIMARY KEY,
    lot_code      TEXT NOT NULL REFERENCES parking_lots(code),
    first_name    TEXT NOT NULL,
    last_name     TEXT NOT NULL,
    plate         TEXT NOT NULL,
    starts_at     TEXT NOT NULL,
    ends_at       TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending'
                  CHECK (status IN ('pending', 'confirmed', 'rejected', 'cancelled')),
    decision_note TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reservations_status ON reservations(status);
CREATE INDEX IF NOT EXISTS idx_reservations_plate  ON reservations(plate);
CREATE INDEX IF NOT EXISTS idx_reservations_lot    ON reservations(lot_code, starts_at);


-- ---------------------------------------------------------------------------------------
-- Human-in-the-loop escalation.
--
-- The two agents do not call each other. They meet here: the customer agent writes an
-- approval request, the admin agent reads it, drafts a briefing, and writes back a decision.
-- Putting the hand-off in the database rather than in memory means an escalation survives a
-- restart, can be retried after a channel outage, and leaves an audit trail of who did what.
-- ---------------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS approval_requests (
    id                    TEXT PRIMARY KEY,
    reservation_reference TEXT NOT NULL REFERENCES reservations(reference) ON DELETE CASCADE,
    status                TEXT NOT NULL DEFAULT 'pending'
                          CHECK (status IN ('pending', 'approved', 'rejected', 'expired',
                                            'failed')),
    channel               TEXT NOT NULL,
    briefing              TEXT NOT NULL,
    recommendation        TEXT NOT NULL
                          CHECK (recommendation IN ('approve', 'reject', 'review')),
    risk_notes            TEXT,          -- JSON array of strings
    delivered_at          TEXT,
    delivery_error        TEXT,
    decided_by            TEXT,
    decision_note         TEXT,
    raw_reply             TEXT,
    decided_at            TEXT,
    expires_at            TEXT,
    -- Set once the confirmed reservation has been recorded in the ledger by the MCP server.
    -- Kept here rather than inferred from the file so that a retry knows what is outstanding
    -- without having to parse and match the ledger back.
    ledger_written_at     TEXT,
    ledger_error          TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_requests(status, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_approval_open_per_reservation
    ON approval_requests(reservation_reference)
    WHERE status = 'pending';

-- Append-only. This is the record of the conversation between the agents and the human.
CREATE TABLE IF NOT EXISTS escalation_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL REFERENCES approval_requests(id) ON DELETE CASCADE,
    actor      TEXT NOT NULL
               CHECK (actor IN ('customer_agent', 'admin_agent', 'administrator', 'system')),
    kind       TEXT NOT NULL,
    detail     TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_escalation_events_request
    ON escalation_events(request_id, id);

-- Outbound messages back to the customer, so the decision reaches the person who asked.
CREATE TABLE IF NOT EXISTS customer_notifications (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    reservation_reference TEXT NOT NULL REFERENCES reservations(reference) ON DELETE CASCADE,
    message               TEXT NOT NULL,
    created_at            TEXT NOT NULL,
    delivered_at          TEXT
);

CREATE INDEX IF NOT EXISTS idx_customer_notifications_ref
    ON customer_notifications(reservation_reference, id);
