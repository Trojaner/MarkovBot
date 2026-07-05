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

create table if not exists
    pending_imports (
        channel_id numeric not null primary key,
        user_id numeric null,
        started timestamp not null default now()
    );
