"""Discord's dark theme (post-2023 refresh) for every image the bot
renders, so cards and charts sit natively in the chat. Neutrals are the
client's surface and text tokens; the data hue is Blurple, stepped
lighter so it clears 3:1 on the card surface."""

# Surfaces: chat background, card (embed / secondary), deepest (tertiary).
CHAT = "#313338"
SURFACE = "#2B2D31"
PANEL = "#383A40"  # input field / chips
HAIRLINE = "#3F4147"
TRACK = "#3A3C42"

# Text: header primary, text normal, text muted, interactive muted.
INK = "#F2F3F5"
INK_2 = "#DBDEE1"
MUTED = "#949BA4"
FAINT = "#6D6F78"

BLURPLE = "#5865F2"  # brand
ACCENT = "#6772F4"  # Blurple for marks (3:1 on SURFACE)
ACCENT_SOFT = "#949CF7"  # Blurple for small text: kickers, archetype
ACCENT_DIM = "#41468A"  # non-highlighted bars
ACCENT_MID = "#4F59C9"
RISE = "#23A55A"  # Discord green
FALL = "#F23F43"  # Discord red

# Sequential ramp for heatmaps: surface -> Blurple -> near white.
HEAT = ("#33353C", "#363A5E", "#3D4588", "#4A55C2", "#6772F4", "#9AA1F7", "#D6D9FC")

# Categorical order, validated on SURFACE (dark): lightness band, chroma,
# adjacent CVD >= 8, normal-vision floor, 3:1 contrast all pass.
SERIES = (
    "#6772F4",  # blurple
    "#B8841A",  # gold
    "#E04A9A",  # fuchsia
    "#1F9E55",  # green
    "#8A75E3",  # violet
    "#E0484B",  # red
    "#1C8AD0",  # blue
    "#C56A1F",  # orange
)

# Two more for charts with ten series (/leaderboard), after the eight above.
SERIES_10 = SERIES + (
    "#169C9C",  # teal
    "#9A9F2A",  # olive
)
