import discord


def success(title: str = "Successful") -> discord.Embed:
    return discord.Embed(title=title, colour=discord.Colour.green())


def info(title: str = "Info") -> discord.Embed:
    return discord.Embed(title=title, colour=discord.Colour.blue())


def error(title: str = "Error") -> discord.Embed:
    return discord.Embed(title=title, colour=discord.Colour.red())
