"""
Unit tests for ArtifactCleaner module.

Validates:
1. Supported artifact patterns across categories A, B, C, and D.
2. Case-insensitive detection and punctuation variations.
3. Preservation of ordinary publisher mentions in Level 1 conservative masking.
4. Null and empty input safety.
5. DataFrame row count, ID, and label preservation.
6. Deterministic output reproducibility.
7. Non-destructive text cleaning (no accidental deletion of the full article).
"""

import pandas as pd
import pytest

from fraudspotter.data.artifact_cleaner import ArtifactCleaner, CleaningResult


@pytest.fixture
def cleaner() -> ArtifactCleaner:
    return ArtifactCleaner()


def test_photo_image_attribution_level1(cleaner: ArtifactCleaner):
    text = "Breaking News. Featured Image via Getty Images. The Senate passed the bill today."
    res = cleaner.clean_text_level1("Headline", text)
    assert "Featured Image" not in res.cleaned_body
    assert "Getty Images" not in res.cleaned_body
    assert "Senate passed the bill today." in res.cleaned_body
    assert res.has_photo_image is True
    assert res.has_any_artifact is True


def test_formal_reuters_dateline_level1(cleaner: ArtifactCleaner):
    body = "WASHINGTON (Reuters) - The president signed the executive order on Tuesday."
    res = cleaner.clean_text_level1("White House Update", body)
    assert not res.cleaned_body.startswith("WASHINGTON (Reuters) -")
    assert "The president signed the executive order on Tuesday." in res.cleaned_body
    assert res.has_dateline_source is True


def test_reuters_case_insensitivity_and_variations(cleaner: ArtifactCleaner):
    body1 = "LONDON (reuters) -- The prime minister announced elections."
    res1 = cleaner.clean_text_level1("", body1)
    assert "The prime minister announced elections." in res1.cleaned_body

    body2 = "Reuters: Foreign ministers gathered for talks."
    res2 = cleaner.clean_text_level1("", body2)
    assert "Foreign ministers gathered for talks." in res2.cleaned_body


def test_ordinary_publisher_mention_preserved_in_level1(cleaner: ArtifactCleaner):
    # In Level 1, ordinary sentences discussing Reuters as a news subject must be preserved
    body = (
        "The spokesperson cited a recent report by Reuters regarding renewable energy investments."
    )
    res = cleaner.clean_text_level1("Energy Report", body)
    assert "Reuters" in res.cleaned_body
    assert "renewable energy investments" in res.cleaned_body
    assert res.has_publisher_mention is True
    assert res.has_dateline_source is False  # Not a dateline


def test_level2_aggressive_publisher_masking(cleaner: ArtifactCleaner):
    body = "According to Reuters, official delegates agreed on terms."
    res = cleaner.clean_text_level2("Trade Summit", body)
    assert "Reuters" not in res.cleaned_body
    assert "[MASK]" in res.cleaned_body


def test_cms_scraping_boilerplate(cleaner: ArtifactCleaner):
    body = "An unexpected discovery occurred. Video body Read more at our site."
    res = cleaner.clean_text_level1("", body)
    assert "Video body" not in res.cleaned_body
    assert "Read more" not in res.cleaned_body
    assert "An unexpected discovery occurred." in res.cleaned_body
    assert res.has_cms_boilerplate is True


def test_empty_and_none_handling(cleaner: ArtifactCleaner):
    res1 = cleaner.clean_text_level1(None, None)
    assert isinstance(res1, CleaningResult)
    assert res1.cleaned_title == ""
    assert res1.cleaned_body == ""
    assert res1.has_any_artifact is False

    res2 = cleaner.clean_text_level1("", "   ")
    assert res2.cleaned_body == ""


def test_clean_dataframe_preserves_structure(cleaner: ArtifactCleaner):
    df = pd.DataFrame(
        {
            "record_id": [101, 102, 103],
            "title": [
                "Title A",
                "Featured Image via Breitbart",
                "Clean Title",
            ],
            "body": [
                "WASHINGTON (Reuters) - Fact text here.",
                "Normal body without datelines.",
                "Ordinary story about commerce.",
            ],
            "label": [1, 0, 1],
            "duplicate_group": [1, 2, 3],
            "split": ["val", "val", "val"],
        }
    )

    cleaned_df = cleaner.clean_dataframe(df, level=1)

    assert len(cleaned_df) == 3
    assert list(cleaned_df["record_id"]) == [101, 102, 103]
    assert list(cleaned_df["label"]) == [1, 0, 1]
    assert "has_any_artifact" in cleaned_df.columns
    assert "has_dateline_source" in cleaned_df.columns
    assert bool(cleaned_df.iloc[0]["has_dateline_source"]) is True
    assert "WASHINGTON (Reuters) -" not in cleaned_df.iloc[0]["body"]


def test_deterministic_output(cleaner: ArtifactCleaner):
    text = "NEW YORK (Reuters) - Stock markets rallied today. Featured Image via Getty Images."
    res1 = cleaner.clean_text_level1("Market Close", text)
    res2 = cleaner.clean_text_level1("Market Close", text)
    assert res1.cleaned_title == res2.cleaned_title
    assert res1.cleaned_body == res2.cleaned_body
    assert res1.has_any_artifact == res2.has_any_artifact
