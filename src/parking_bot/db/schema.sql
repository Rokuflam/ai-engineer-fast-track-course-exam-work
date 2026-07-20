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
