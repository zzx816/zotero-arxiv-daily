from types import SimpleNamespace

import pytest

from zotero_arxiv_daily.research_ranking import research_rank


def test_weighted_ranking():
    papers = [SimpleNamespace(title=t, abstract="", score=s, url="test") for t, s in [
        ("zero-shot", 5), ("GZSL underwater acoustic", 4.9), ("feature generation", 4)
    ]]
    ranked = research_rank(papers, ["zero-shot", "GZSL", "feature generation"])
    assert ranked[0] is papers[1]
    assert [p.score for p in ranked] == pytest.approx([9.4, 6.75, 1.75])
    assert research_rank([papers[1]], ["GZSL"])[0].score == pytest.approx(7)
