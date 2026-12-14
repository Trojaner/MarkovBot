import os
import threading
from concurrent.futures import ThreadPoolExecutor

from markovbot.insights import charts


def open_files() -> int:
    return len(os.listdir("/dev/fd"))


def draw(title: str) -> None:
    charts.line_chart(range(3), [("Ada", [1, 2, 3]), ("Bo", [3, 2, 1])], title, dates=False)


def test_charts_from_many_threads_share_their_open_font_files():
    # matplotlib keeps fonts open per calling thread; the bot once ran out of file handles that way.
    draw("First")
    before = open_files()
    workers = 4
    together = threading.Barrier(workers)

    def work(number: int) -> None:
        together.wait()  # every call on its own thread
        draw(f"Chart {number}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, range(workers)))
    assert open_files() - before < 5
