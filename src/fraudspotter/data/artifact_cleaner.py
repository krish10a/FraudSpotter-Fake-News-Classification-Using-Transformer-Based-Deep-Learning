"""
Deterministic Artifact Detection and Cleaning Module for FraudSpotter.

Identifies, categorizes, and masks dataset shortcuts and publisher/scraping artifacts
in article titles and bodies across two rigorous sensitivity levels:
  - Level 1 (Conservative): Removes only explicit photo credits, leading datelines,
    and scraping boilerplate; preserves ordinary article text and body mentions.
  - Level 2 (Aggressive): Stress-test variant that additionally masks publisher
    attributions and publisher names in identifiable source contexts.

Artifact Categories:
  - Category A: Photo & Image Attribution (e.g. 'Featured Image via...', 'Getty Images')
  - Category B: Publisher Datelines & Source Attribution (e.g. 'WASHINGTON (Reuters) -')
  - Category C: CMS & Scraping Boilerplate (e.g. 'Read more:', 'Video body')
  - Category D: General Publisher Mentions (e.g. 'Reuters', 'Breitbart' in normal sentences)
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Pattern, Tuple
import pandas as pd


@dataclass
class CleaningResult:
    """Container for artifact cleaning and detection outputs."""

    cleaned_title: str
    cleaned_body: str
    detected_artifacts: List[Dict[str, Any]] = field(default_factory=list)
    category_counts: Dict[str, int] = field(
        default_factory=lambda: {
            "photo_image": 0,
            "dateline_source": 0,
            "cms_boilerplate": 0,
            "publisher_mention": 0,
        }
    )
    has_any_artifact: bool = False
    has_photo_image: bool = False
    has_dateline_source: bool = False
    has_cms_boilerplate: bool = False
    has_publisher_mention: bool = False


class ArtifactCleaner:
    """Deterministic, rule-based detector and cleaner for dataset shortcuts and artifacts."""

    # Category A: Photo and Image Attribution (Fast, Non-Backtracking)
    PHOTO_IMAGE_PATTERNS: List[Tuple[str, Pattern]] = [
        (
            "featured_image_via",
            re.compile(
                r"(?i)\bfeatured\s+image(?:\s+(?:via|by|courtesy\s+of|credit:?))?\b"
            ),
        ),
        (
            "image_via",
            re.compile(r"(?i)\bimage\s+via\b"),
        ),
        (
            "photo_credit",
            re.compile(
                r"(?i)\b(?:photo|image|picture)\s*(?:credit|by|courtesy\s+of)\s*[:\-–—]"
            ),
        ),
        (
            "getty_images",
            re.compile(r"(?i)\bGetty(?:\s+Images)?\b"),
        ),
        (
            "generic_photo_credit_parens",
            re.compile(
                r"(?i)\((?:Photo|Image|Credit)\s*:[^\)\n]{1,80}\)"
            ),
        ),
    ]

    # Category B: Publisher Datelines and Source Attribution Prefixes
    # Specifically targeted at the first 300 characters of the body or title
    DATELINE_PATTERNS: List[Tuple[str, Pattern]] = [
        (
            "reuters_formal_dateline",
            re.compile(
                r"^\s*(?:[A-Z\s,–—]{2,35}\s*)?\(\s*Reuters\s*\)\s*[-–—:]\s*",
                re.IGNORECASE,
            ),
        ),
        (
            "reuters_prefix_colon",
            re.compile(
                r"^\s*Reuters\s*[:\-–—]\s*",
                re.IGNORECASE,
            ),
        ),
        (
            "breitbart_byline_prefix",
            re.compile(
                r"^\s*(?:By\s+)?[A-Z\s\.'\-–—]{2,40}\s*[-–—/]\s*(?:Breitbart(?:\s+News)?)\s*[:\-–—]\s*",
                re.IGNORECASE,
            ),
        ),
        (
            "source_prefix_tag",
            re.compile(
                r"^\s*(?:Source|Via|Originally\s+published\s+by)\s*:\s*[A-Za-z0-9\s,\.'\-–—]+?[-–—:]\s*",
                re.IGNORECASE,
            ),
        ),
        (
            "ap_formal_dateline",
            re.compile(
                r"^\s*(?:[A-Z\s,–—]{2,35}\s*)?\(\s*(?:AP|Associated\s+Press)\s*\)\s*[-–—:]\s*",
                re.IGNORECASE,
            ),
        ),
    ]

    # Category C: CMS and Scraping Boilerplate
    CMS_BOILERPLATE_PATTERNS: List[Tuple[str, Pattern]] = [
        (
            "read_more",
            re.compile(
                r"(?i)\bread\s+more(?:\s*(?:at|on|here|:|\.\.\.))?\b",
            ),
        ),
        (
            "featured_image_standalone",
            re.compile(
                r"(?i)\bfeatured\s+image\b",
            ),
        ),
        (
            "video_body",
            re.compile(
                r"(?i)\bvideo\s+body\b",
            ),
        ),
        (
            "twitter_embedded_link",
            re.compile(
                r"(?i)https?://(?:www\.)?twitter\.com/[A-Za-z0-9_]+/status/\d+",
            ),
        ),
        (
            "follow_us_boilerplate",
            re.compile(
                r"(?i)\bfollow\s+(?:us|me)\s+on\s+(?:twitter|facebook|instagram)\b[^\.\n]{0,60}",
            ),
        ),
    ]

    # Category D: General Publisher Mentions (for auditing & aggressive Level 2 masking)
    PUBLISHER_MENTION_PATTERNS: List[Tuple[str, Pattern]] = [
        (
            "reuters_mention",
            re.compile(r"\bReuters\b", re.IGNORECASE),
        ),
        (
            "breitbart_mention",
            re.compile(r"\bBreitbart(?:\s+News)?\b", re.IGNORECASE),
        ),
        (
            "associated_press_mention",
            re.compile(r"\b(?:Associated\s+Press|\bAP\b)", re.IGNORECASE),
        ),
        (
            "new_york_times_mention",
            re.compile(r"\b(?:The\s+)?New\s+York\s+Times\b", re.IGNORECASE),
        ),
    ]

    # Level 2 Contextual Attribution Patterns (aggressive source masking)
    LEVEL2_ATTRIBUTION_PATTERNS: List[Tuple[str, Pattern]] = [
        (
            "reporting_by_publisher",
            re.compile(
                r"(?i)\b(?:reporting|reported|written|contributed)\s+by\s+[A-Za-z\s]{1,40}(?:for|to|of)\s+(?:Reuters|Breitbart|AP|Associated\s+Press)\b"
            ),
        ),
        (
            "according_to_publisher",
            re.compile(
                r"(?i)\baccording\s+to\s+(?:Reuters|Breitbart(?:\s+News)?|The\s+Associated\s+Press)\b"
            ),
        ),
        (
            "told_publisher",
            re.compile(
                r"(?i)\btold\s+(?:Reuters|Breitbart(?:\s+News)?|The\s+Associated\s+Press)\b"
            ),
        ),
    ]

    def __init__(self, mask_token: str = "[MASK]") -> None:
        """Initialize cleaner with optional replacement mask token."""
        self.mask_token = mask_token

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Normalize multiple spaces and consecutive newlines cleanly."""
        if not text:
            return ""
        # Collapse multiple spaces and tabs
        text = re.sub(r"[ \t]+", " ", text)
        # Collapse excessive newlines
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()

    def detect_artifacts(self, title: str, body: str) -> List[Dict[str, Any]]:
        """
        Inspect title and body text and return all detected artifact occurrences.
        Does not mutate the input text.
        """
        detected: List[Dict[str, Any]] = []
        combined_text = f"{title or ''} {body or ''}"
        lead_body = (body or "")[:300]

        # Category A: Photo & Image
        for name, pat in self.PHOTO_IMAGE_PATTERNS:
            for match in pat.finditer(combined_text):
                detected.append(
                    {
                        "category": "photo_image",
                        "name": name,
                        "matched_text": match.group(0),
                        "span": match.span(),
                    }
                )

        # Category B: Datelines (checked at start of body)
        for name, pat in self.DATELINE_PATTERNS:
            match = pat.search(lead_body)
            if match:
                detected.append(
                    {
                        "category": "dateline_source",
                        "name": name,
                        "matched_text": match.group(0),
                        "span": match.span(),
                    }
                )

        # Category C: CMS Boilerplate
        for name, pat in self.CMS_BOILERPLATE_PATTERNS:
            for match in pat.finditer(combined_text):
                detected.append(
                    {
                        "category": "cms_boilerplate",
                        "name": name,
                        "matched_text": match.group(0),
                        "span": match.span(),
                    }
                )

        # Category D: Publisher Mentions
        for name, pat in self.PUBLISHER_MENTION_PATTERNS:
            for match in pat.finditer(combined_text):
                detected.append(
                    {
                        "category": "publisher_mention",
                        "name": name,
                        "matched_text": match.group(0),
                        "span": match.span(),
                    }
                )

        return detected

    def clean_text_level1(
        self, title: Optional[str], body: Optional[str]
    ) -> CleaningResult:
        """
        Level 1 (Conservative Metadata Masking):
        - Removes leading datelines at the beginning of the body.
        - Removes explicit photo attribution and scraping watermarks ('Featured Image via', 'Image via', 'Getty Images').
        - Removes scraping/CMS boilerplate ('Read more:', 'Video body').
        - Preserves ordinary body sentences and natural publisher mentions.
        """
        c_title = str(title or "")
        c_body = str(body or "")

        detected = self.detect_artifacts(c_title, c_body)

        # 1. Clean Datelines from start of body (only first 300 chars)
        lead_chunk = c_body[:300]
        rest_body = c_body[300:]
        for _, pat in self.DATELINE_PATTERNS:
            lead_chunk = pat.sub("", lead_chunk)
        c_body = lead_chunk + rest_body

        # 2. Clean Photo & Image Attribution across title and body
        for _, pat in self.PHOTO_IMAGE_PATTERNS:
            c_title = pat.sub(" ", c_title)
            c_body = pat.sub(" ", c_body)

        # 3. Clean CMS & Scraping Boilerplate
        for _, pat in self.CMS_BOILERPLATE_PATTERNS:
            c_title = pat.sub(" ", c_title)
            c_body = pat.sub(" ", c_body)

        # Normalize whitespace
        c_title = self._normalize_whitespace(c_title)
        c_body = self._normalize_whitespace(c_body)

        # Count categories
        cat_counts = {
            "photo_image": sum(1 for d in detected if d["category"] == "photo_image"),
            "dateline_source": sum(
                1 for d in detected if d["category"] == "dateline_source"
            ),
            "cms_boilerplate": sum(
                1 for d in detected if d["category"] == "cms_boilerplate"
            ),
            "publisher_mention": sum(
                1 for d in detected if d["category"] == "publisher_mention"
            ),
        }

        return CleaningResult(
            cleaned_title=c_title,
            cleaned_body=c_body,
            detected_artifacts=detected,
            category_counts=cat_counts,
            has_any_artifact=len(detected) > 0,
            has_photo_image=cat_counts["photo_image"] > 0,
            has_dateline_source=cat_counts["dateline_source"] > 0,
            has_cms_boilerplate=cat_counts["cms_boilerplate"] > 0,
            has_publisher_mention=cat_counts["publisher_mention"] > 0,
        )

    def clean_text_level2(
        self, title: Optional[str], body: Optional[str]
    ) -> CleaningResult:
        """
        Level 2 (Aggressive Publisher Masking):
        - Applies Level 1 conservative masking.
        - Additionally masks explicit contextual publisher attributions
          ('according to Reuters', 'reported by Reuters', 'told Breitbart News').
        - Masks isolated publisher names in attribution contexts.
        """
        # Start from Level 1
        res1 = self.clean_text_level1(title, body)
        c_title = res1.cleaned_title
        c_body = res1.cleaned_body

        # Apply Level 2 Contextual Attributions
        for _, pat in self.LEVEL2_ATTRIBUTION_PATTERNS:
            c_title = pat.sub(f"according to {self.mask_token}", c_title)
            c_body = pat.sub(f"according to {self.mask_token}", c_body)

        # Mask explicit standalone publisher mentions in source contexts
        reuters_context = re.compile(
            r"(?i)\b(?:Reuters|Breitbart(?:\s+News)?)\b"
        )
        c_title = reuters_context.sub(self.mask_token, c_title)
        c_body = reuters_context.sub(self.mask_token, c_body)

        c_title = self._normalize_whitespace(c_title)
        c_body = self._normalize_whitespace(c_body)

        return CleaningResult(
            cleaned_title=c_title,
            cleaned_body=c_body,
            detected_artifacts=res1.detected_artifacts,
            category_counts=res1.category_counts,
            has_any_artifact=res1.has_any_artifact,
            has_photo_image=res1.has_photo_image,
            has_dateline_source=res1.has_dateline_source,
            has_cms_boilerplate=res1.has_cms_boilerplate,
            has_publisher_mention=res1.has_publisher_mention,
        )

    def clean_dataframe(
        self,
        df: pd.DataFrame,
        level: int = 1,
        title_col: str = "title",
        body_col: str = "body",
    ) -> pd.DataFrame:
        """
        Apply artifact cleaning to an entire pandas DataFrame.
        Guarantees that row ordering, record IDs, and labels are preserved.
        """
        cleaned_df = df.copy()

        # Handle nulls safely
        titles = cleaned_df[title_col].fillna("").astype(str).tolist()
        bodies = (
            cleaned_df[body_col].fillna("").astype(str).tolist()
            if body_col in cleaned_df.columns
            else cleaned_df["text"].fillna("").astype(str).tolist()
        )

        clean_fn = self.clean_text_level1 if level == 1 else self.clean_text_level2

        cleaned_titles = []
        cleaned_bodies = []
        has_artifacts = []
        has_datelines = []
        has_photo_images = []
        has_cms_boilerplates = []
        has_publisher_mentions = []

        for t, b in zip(titles, bodies):
            res = clean_fn(t, b)
            cleaned_titles.append(res.cleaned_title)
            cleaned_bodies.append(res.cleaned_body)
            has_artifacts.append(res.has_any_artifact)
            has_datelines.append(res.has_dateline_source)
            has_photo_images.append(res.has_photo_image)
            has_cms_boilerplates.append(res.has_cms_boilerplate)
            has_publisher_mentions.append(res.has_publisher_mention)

        cleaned_df[title_col] = cleaned_titles
        if body_col in cleaned_df.columns:
            cleaned_df[body_col] = cleaned_bodies
        if "combined_text" in cleaned_df.columns:
            cleaned_df["combined_text"] = [
                f"{t} {b}".strip() for t, b in zip(cleaned_titles, cleaned_bodies)
            ]

        # Add diagnostic metadata columns
        cleaned_df["has_any_artifact"] = has_artifacts
        cleaned_df["has_dateline_source"] = has_datelines
        cleaned_df["has_photo_image"] = has_photo_images
        cleaned_df["has_cms_boilerplate"] = has_cms_boilerplates
        cleaned_df["has_publisher_mention"] = has_publisher_mentions

        return cleaned_df
