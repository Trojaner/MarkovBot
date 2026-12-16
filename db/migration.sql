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

-- Who wrote a message (kind: 0 a person, 1 a bot or webhook, 2 Discord
-- itself) and what came with the text (metadata; null when not collected).
-- deleted_inferred: gone when the channel was read again, not seen being
-- deleted.
alter table messages add column if not exists deleted boolean not null default false;
alter table messages add column if not exists type smallint not null default 0;
alter table messages add column if not exists kind smallint not null default 0;
alter table messages add column if not exists metadata jsonb;
alter table messages add column if not exists deleted_inferred boolean not null default false;

-- People as Discord describes them. fetched: when an import last asked for
-- the whole profile.
create table if not exists
    user_profiles (
        user_id numeric not null primary key,
        username text null,
        discriminator text null,
        global_name text null,
        avatar text null,
        banner text null,
        accent_color integer null,
        bio text null,
        pronouns text null,
        bot boolean null,
        system boolean null,
        public_flags bigint null,
        avatar_decoration jsonb null,
        primary_guild jsonb null,
        collectibles jsonb null,
        updated timestamp not null default now(),
        fetched timestamp null
    );

-- Only for people who changed something for that server.
create table if not exists
    user_server_profiles (
        guild_id numeric not null,
        user_id numeric not null,
        nick text null,
        avatar text null,
        banner text null,
        bio text null,
        pronouns text null,
        avatar_decoration jsonb null,
        roles jsonb null,
        joined_at text null,
        premium_since text null,
        updated timestamp not null default now(),
        primary key (guild_id, user_id)
    );

-- Avatar images by Discord's hash. guild_id is 0 for the account's own
-- avatar; image is null when Discord no longer has it.
create table if not exists
    user_avatars (
        user_id numeric not null,
        guild_id numeric not null default 0,
        hash text not null,
        image bytea null,
        stored timestamp not null default now(),
        primary key (user_id, guild_id, hash)
    );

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

-- Reactions Discord counts that no row stands for: bots' ones, and a
-- person's second one with the same emoji (normal and super).
create table if not exists
    reaction_extras (
        message_id numeric not null,
        emoji text not null,
        count integer not null,
        primary key (message_id, emoji)
    );

-- Custom emojis and stickers people used or a client's servers have. stored
-- is when the image was downloaded; one that is stored without an image was
-- gone by then. guild_id is the server it belongs to, where a client said so.
create table if not exists
    custom_emojis (
        emoji_id numeric not null primary key,
        name text not null,
        animated boolean not null default false,
        image bytea null,
        stored timestamp null
    );

-- format is Discord's: 1 PNG, 2 animated PNG, 3 Lottie (JSON), 4 GIF.
create table if not exists
    stickers (
        sticker_id numeric not null primary key,
        name text not null,
        format smallint not null,
        image bytea null,
        stored timestamp null
    );

alter table custom_emojis add column if not exists guild_id numeric null;
alter table stickers add column if not exists guild_id numeric null;

-- Channels with a period being read again: how far it got, and the message
-- it stops before. Stopped ones failed and wait for /import with "continue".
create table if not exists
    import_rereads (
        channel_id numeric not null primary key,
        last_message_id numeric not null,
        until_message_id numeric not null,
        label text not null default '',
        stopped boolean not null default false
    );

alter table import_rereads add column if not exists label text not null default '';
alter table import_rereads add column if not exists stopped boolean not null default false;
alter table import_rereads add column if not exists started timestamp not null default now();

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
