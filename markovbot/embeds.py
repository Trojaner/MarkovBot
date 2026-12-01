import discord

from .i18n import Strings

T = Strings({
    "success": ("Successful", "Başarılı"),
    "info": ("Info", "Bilgi"),
    "error": ("Error", "Hata"),
})


def success(title: str | None = None, lang: str = "en") -> discord.Embed:
    return discord.Embed(title=title or T(lang, "success"), colour=discord.Colour.green())


def info(title: str | None = None, lang: str = "en") -> discord.Embed:
    return discord.Embed(title=title or T(lang, "info"), colour=discord.Colour.blue())


def error(title: str | None = None, lang: str = "en") -> discord.Embed:
    return discord.Embed(title=title or T(lang, "error"), colour=discord.Colour.red())
