create table if not exists
    messages (
        message_id numeric not null primary key,
        guild_id numeric not null,
        user_id numeric not null,
        channel_id numeric not null,
        content varchar(5000) not null,
        time timestamp not null
    );

create index if not exists messages_guild_user_index on messages (guild_id, user_id);

create index if not exists messages_channel_user_time_index on messages (channel_id, user_id, time desc);

create index if not exists messages_channel_time_index on messages (channel_id, time desc);

-- Insertion order for the mirror's delta sync. Nullable with a sequence
-- default, so adding it does not rewrite existing rows.
create sequence if not exists messages_seq_seq;
alter table messages add column if not exists seq bigint;
alter table messages alter column seq set default nextval('messages_seq_seq');
alter sequence messages_seq_seq owned by messages.seq;
create index if not exists messages_seq_index on messages (seq) where seq is not null;

-- Who reacted to which message. emoji is a custom emoji's id or the
-- character itself; the message itself may not be stored.
create table if not exists
    reactions (
        message_id numeric not null,
        user_id numeric not null,
        emoji text not null,
        emoji_name text not null,
        animated boolean not null default false,
        guild_id numeric not null,
        channel_id numeric not null,
        primary key (message_id, user_id, emoji)
    );

create index if not exists reactions_guild_user_index on reactions (guild_id, user_id);

-- Channels with a period being read again: how far it got, and the message
-- it stops before.
create table if not exists
    import_rereads (
        channel_id numeric not null primary key,
        last_message_id numeric not null,
        until_message_id numeric not null
    );

create table if not exists
    pending_imports (
        channel_id numeric not null primary key,
        user_id numeric null,
        started timestamp not null default now()
    );

-- Semantic features; requires pgvector >= 0.7.
create extension if not exists vector;

create table if not exists
    message_embeddings (
        message_id numeric not null primary key
            references messages (message_id) on delete cascade,
        guild_id numeric not null,
        user_id numeric not null,
        channel_id numeric not null,
        embedding halfvec(384) null,
        content_hash text null,
        skipped boolean not null default false,
        duplicate_of numeric null,
        embedded_at timestamp not null default now()
    );

-- Reads of embeddings (search, dedup, sampling) are served by the bot's
-- local mirror, so message_embeddings carries no secondary indexes beyond
-- seq: index maintenance (above all HNSW) dominated insert cost.
drop index if exists message_embeddings_hnsw_index;
drop index if exists message_embeddings_hash_index;
drop index if exists message_embeddings_guild_user_index;
drop index if exists message_embeddings_guild_channel_index;
drop index if exists message_embeddings_duplicate_index;
drop index if exists message_embeddings_guild_embedded_index;

create table if not exists
    user_style (
        guild_id numeric not null,
        user_id numeric not null,
        centroid halfvec(384) not null,
        message_count integer not null,
        updated timestamp not null default now(),
        primary key (guild_id, user_id)
    );

create sequence if not exists message_embeddings_seq_seq;
alter table message_embeddings add column if not exists seq bigint;
alter table message_embeddings alter column seq set default nextval('message_embeddings_seq_seq');
alter sequence message_embeddings_seq_seq owned by message_embeddings.seq;
create index if not exists message_embeddings_seq_index on message_embeddings (seq) where seq is not null;
