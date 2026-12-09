"""Geographically validated Indian candidate locations & Köppen-Geiger climate resolver."""

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from services.koppen_service import KOPPEN_METADATA, lookup_koppen_climate


@dataclass(frozen=True)
class IndianCandidateLocation:
    """Geographically valid Indian city with published Köppen-Geiger reference code."""

    location_id: str
    name: str
    state: str
    region: str
    lat: float
    lon: float
    reference_koppen_code: str


INDIAN_CANDIDATE_LOCATIONS: Tuple[IndianCandidateLocation, ...] = (
    IndianCandidateLocation("kochi", "Kochi", "Kerala", "Malabar Coast", 9.9312, 76.2673, "Am"),
    IndianCandidateLocation("thiruvananthapuram", "Thiruvananthapuram", "Kerala", "South Coast", 8.5241, 76.9366, "Am"),
    IndianCandidateLocation("mangaluru", "Mangaluru", "Karnataka", "Konkan-Malabar Coast", 12.9141, 74.8560, "Am"),
    IndianCandidateLocation("panaji", "Panaji", "Goa", "Konkan Coast", 15.4909, 73.8278, "Am"),
    IndianCandidateLocation("mumbai", "Mumbai", "Maharashtra", "Konkan Coast", 19.0760, 72.8777, "Am"),
    IndianCandidateLocation("port_blair", "Port Blair", "Andaman & Nicobar", "Bay Islands", 11.6234, 92.7265, "Am"),
    IndianCandidateLocation("chennai", "Chennai", "Tamil Nadu", "Coromandel Coast", 13.0827, 80.2707, "Aw"),
    IndianCandidateLocation("visakhapatnam", "Visakhapatnam", "Andhra Pradesh", "East Coast", 17.6868, 83.2185, "Aw"),
    IndianCandidateLocation("kolkata", "Kolkata", "West Bengal", "Gangetic Delta", 22.5726, 88.3639, "Aw"),
    IndianCandidateLocation("bhubaneswar", "Bhubaneswar", "Odisha", "Eastern Coastal Plain", 20.2961, 85.8245, "Aw"),
    IndianCandidateLocation("guwahati", "Guwahati", "Assam", "Brahmaputra Valley", 26.1445, 91.7362, "Cwa"),
    IndianCandidateLocation("bengaluru", "Bengaluru", "Karnataka", "Deccan Plateau", 12.9716, 77.5946, "Aw"),
    IndianCandidateLocation("hyderabad", "Hyderabad", "Telangana", "Deccan Plateau", 17.3850, 78.4867, "BSh"),
    IndianCandidateLocation("nagpur", "Nagpur", "Maharashtra", "Central India", 21.1458, 79.0882, "Aw"),
    IndianCandidateLocation("ahmedabad", "Ahmedabad", "Gujarat", "Western Semi-Arid", 23.0225, 72.5714, "BSh"),
    IndianCandidateLocation("new_delhi", "New Delhi", "Delhi", "Indo-Gangetic Plain", 28.6139, 77.2090, "Cwa"),
    IndianCandidateLocation("jaipur", "Jaipur", "Rajasthan", "Eastern Rajasthan", 26.9124, 75.7873, "BSh"),
    IndianCandidateLocation("jaisalmer", "Jaisalmer", "Rajasthan", "Thar Desert", 26.9157, 70.9083, "BWh"),
    IndianCandidateLocation("shimla", "Shimla", "Himachal Pradesh", "Western Himalayas", 31.1048, 77.1734, "Cwb"),
    IndianCandidateLocation("leh", "Leh", "Ladakh", "Trans-Himalayan Plateau", 34.1526, 77.5771, "BWk"),
)


def resolve_location_koppen(loc: IndianCandidateLocation) -> Dict[str, Any]:
    """
    Resolve coordinate-based Köppen-Geiger climate classification.

    Uses local geospatial raster data when available; otherwise uses the published
    geographic Beck et al. (2018) reference classification for the city coordinates
    (never guessed from instantaneous weather).
    """
    res = lookup_koppen_climate(loc.lat, loc.lon)
    if res.available:
        return {
            "available": True,
            "code": res.code,
            "name": res.name,
            "group": res.group,
            "description": res.description,
            "source": f"Geospatial Raster ({res.source})",
        }

    meta = KOPPEN_METADATA.get(
        loc.reference_koppen_code,
        {
            "name": f"Köppen Class {loc.reference_koppen_code}",
            "group": f"Group {loc.reference_koppen_code[:1]}",
            "description": "Published Köppen-Geiger regional climate zone.",
        },
    )
    return {
        "available": True,
        "code": loc.reference_koppen_code,
        "name": meta["name"],
        "group": meta["group"],
        "description": meta["description"],
        "source": "Published Köppen-Geiger Reference (Beck et al. 2018)",
    }
