CREATE TABLE IF NOT EXISTS conversation_turns (
    conversation_id UUID NOT NULL,
    turn_number BIGINT NOT NULL CHECK (turn_number >= 0),
    -- Store UTF-8 as bytes so valid message strings containing NUL round-trip.
    user_message BYTEA NOT NULL,
    assistant_reply BYTEA NOT NULL,
    PRIMARY KEY (conversation_id, turn_number)
);
