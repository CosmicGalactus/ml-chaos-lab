"""All tables in PostgreSQL. Whichever program starts first creates them."""

import psycopg

SCHEMA = """
-- Every version the platform ever ran, so that it can go back to one without MLflow.
CREATE TABLE IF NOT EXISTS models (
    version         text PRIMARY KEY,
    info            jsonb NOT NULL,
    reference       jsonb NOT NULL,
    model           bytea NOT NULL,
    stored_at       timestamptz NOT NULL DEFAULT now()
);

-- What runs, and what ran before. The newest row counts, and rows are never changed.
CREATE TABLE IF NOT EXISTS releases (
    id              integer PRIMARY KEY,
    action          text NOT NULL CHECK (action IN ('start', 'canary', 'promote', 'rollback')),
    version         text NOT NULL,    -- no foreign key: a version can be refused before it arrives
    champion        text NOT NULL REFERENCES models,
    canary          text REFERENCES models CHECK (canary <> champion),
    share           double precision NOT NULL CHECK (share BETWEEN 0 AND 0.5),
    reason          text NOT NULL,
    made_at         timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (canary IS NOT NULL OR share = 0)
);

CREATE TABLE IF NOT EXISTS predictions (
    txn_id          text PRIMARY KEY,
    card            text NOT NULL,
    event_time      timestamp NOT NULL,    -- simulated clock, so it has no time zone
    features        jsonb NOT NULL,        -- what the model saw; the list varies by version
    score           double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    alert           boolean NOT NULL,
    model_version   text NOT NULL,         -- whose answer counted
    shadow_version  text,                  -- the other version, while one is on trial
    shadow_score    double precision CHECK (shadow_score BETWEEN 0 AND 1),    -- empty: it failed
    shadow_alert    boolean,
    release_id      integer NOT NULL REFERENCES releases,
    kafka_partition integer NOT NULL,
    kafka_offset    bigint NOT NULL,
    -- Real clock. Not now(), which is the start of the transaction and may be before the release.
    scored_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (kafka_partition, kafka_offset)    -- one message, at most one prediction
);
CREATE INDEX IF NOT EXISTS predictions_event_time ON predictions (event_time);
CREATE INDEX IF NOT EXISTS predictions_release ON predictions (release_id);

-- No foreign key: a purchase that was set aside has no prediction, but it still gets its label.
CREATE TABLE IF NOT EXISTS labels (
    txn_id          text PRIMARY KEY,
    is_fraud        boolean NOT NULL,
    known_at        timestamp NOT NULL,    -- simulated clock
    received_at     timestamptz NOT NULL DEFAULT now()    -- real clock
);
CREATE INDEX IF NOT EXISTS labels_known_at ON labels (known_at);

-- How far the labels have been read. Kept here so that it is saved, or lost, together with them.
CREATE TABLE IF NOT EXISTS label_positions (
    kafka_partition integer PRIMARY KEY,
    kafka_offset    bigint NOT NULL
);

-- Set aside, so that someone can look at them and repair them. In an emergency, simple rules answer those
-- that cannot be read completely, but not those with a wrong time.
CREATE TABLE IF NOT EXISTS rejected_events (
    kafka_partition integer NOT NULL,
    kafka_offset    bigint NOT NULL,
    reason          text NOT NULL CHECK (reason IN ('invalid', 'out_of_order')),
    detail          text NOT NULL,
    payload         bytea NOT NULL,    -- raw bytes, because a broken event may not be text
    sent_at         timestamp,         -- simulated clock, if the sender wrote it on the message
    txn_id          text,              -- if at least that much can be read
    alert           boolean,           -- the answer of the simple rules, if there was one
    rule            text,
    rejected_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (kafka_partition, kafka_offset)
);
CREATE INDEX IF NOT EXISTS rejected_events_txn_id ON rejected_events (txn_id);
CREATE INDEX IF NOT EXISTS rejected_events_sent_at ON rejected_events (sent_at);

-- Every round of the monitor. Recovery decides from the newest one, and what it decided can be checked
-- against these rows later.
CREATE TABLE IF NOT EXISTS measurements (
    id              integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at              timestamp NOT NULL,    -- simulated clock
    measured_at     timestamptz NOT NULL DEFAULT now(),    -- real clock
    numbers         jsonb NOT NULL
);

-- What went wrong, what was done about it, and whether that helped. The times are simulated, but for the
-- last two.
CREATE TABLE IF NOT EXISTS incidents (
    id              integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    alarm           text NOT NULL,
    subject         text NOT NULL,         -- the model version, if it is about one
    round_id        integer NOT NULL REFERENCES measurements,    -- what raised the alarm
    opened_at       timestamp NOT NULL,
    cause           text,
    action          text CHECK (action IN ('roll back', 'use simple rules', 'retrain', 'call a human')),
    evidence        jsonb,
    decided_by      text,
    acted_at        timestamp,
    eased_at        timestamp,             -- when the harm stopped
    outcome         text CHECK (outcome IN
                        ('repaired', 'bridged', 'over by itself', 'nothing to do', 'human')),
    note            text NOT NULL DEFAULT '',
    quiet_since     timestamp,             -- since when the alarm has been silent
    closed_at       timestamp,
    retraining      jsonb NOT NULL DEFAULT '{}',    -- how far it is, and what the gate said
    opened_really   timestamptz NOT NULL DEFAULT now(),
    decided_really  timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_incident ON incidents (alarm, subject) WHERE closed_at IS NULL;

-- What an AI said about an incident. Whether anyone listens to it is up to the recovery program.
CREATE TABLE IF NOT EXISTS investigations (
    incident_id     integer NOT NULL REFERENCES incidents,
    investigator    text NOT NULL,         -- the model
    answer          jsonb,                 -- empty if there was none that could be read
    problem         text NOT NULL,         -- why there is no answer
    steps           jsonb NOT NULL,        -- every look it took, and what it saw
    tokens          jsonb NOT NULL,
    dollars         double precision NOT NULL,
    seconds         double precision NOT NULL,
    made_at         timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (incident_id, investigator)
);
"""


def create_tables(connection: psycopg.Connection) -> None:
    with connection.transaction():
        # Several programs may start at once, and creating the same table twice fails.
        connection.execute("SELECT pg_advisory_xact_lock(1)")
        connection.execute(SCHEMA)
