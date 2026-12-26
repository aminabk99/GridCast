"""The grids we forecast, and where the people who use their electricity live.

`points` are (latitude, longitude, weight). Weights are rough metro populations in
millions, so the weather a model sees is the weather most customers feel. They
are a judgement call, not official load shares. Coastal points sit slightly inland,
because a weather-model cell over water stays cool on the days demand is highest.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    code: str  # EIA balancing authority code
    name: str
    region: str
    tz: str
    points: tuple[tuple[float, float, float], ...]
    # PJM's published forecast is stamped one hour early. In every quarter since 2021
    # it fits real demand far better after moving it one hour later (README has numbers).
    operator_shift_hours: int = 0


GRIDS = {
    g.code: g
    for g in [
        Grid(
            "PJM", "PJM", "Mid-Atlantic and parts of the Midwest", "America/New_York",
            (
                (40.00, -75.25, 6.2),   # Philadelphia
                (39.00, -77.25, 6.3),   # Washington DC and northern Virginia
                (41.75, -87.75, 8.0),   # Chicago
                (40.75, -74.25, 5.0),   # northern New Jersey
                (39.25, -76.75, 2.8),   # Baltimore
                (40.50, -80.00, 2.4),   # Pittsburgh
                (41.25, -81.75, 2.2),   # Cleveland
                (40.00, -83.00, 2.2),   # Columbus
                (37.50, -77.50, 1.3),   # Richmond
                (36.75, -76.25, 1.8),   # Norfolk
            ),
            operator_shift_hours=1,
        ),
        Grid(
            "MISO", "MISO", "Midwest down to Louisiana", "Etc/GMT+5",  # Eastern Standard all year
            (
                (42.25, -83.25, 4.3),   # Detroit
                (45.00, -93.25, 3.7),   # Minneapolis
                (38.75, -90.25, 2.8),   # St. Louis
                (39.75, -86.25, 2.1),   # Indianapolis
                (43.00, -88.00, 1.6),   # Milwaukee
                (30.00, -90.00, 1.3),   # New Orleans
                (34.75, -92.25, 0.8),   # Little Rock
                (41.50, -93.50, 0.7),   # Des Moines
                (43.00, -85.75, 1.1),   # Grand Rapids
                (30.50, -91.25, 0.9),   # Baton Rouge
            ),
        ),
        Grid(
            "ERCO", "ERCOT", "Most of Texas", "America/Chicago",
            (
                (32.75, -97.00, 7.8),   # Dallas and Fort Worth
                (29.75, -95.50, 7.3),   # Houston
                (30.25, -97.75, 2.4),   # Austin
                (29.75, -98.50, 2.6),   # San Antonio (nearest cell to the north)
                (32.00, -102.00, 0.4),  # Midland and Odessa
            ),
        ),
        Grid(
            "NYIS", "NYISO", "New York State", "America/New_York",
            (
                (40.75, -74.00, 8.3),   # New York City
                (40.75, -73.25, 2.9),   # Long Island
                (41.00, -73.75, 1.0),   # Westchester
                (42.75, -73.75, 0.9),   # Albany
                (43.00, -76.25, 0.7),   # Syracuse
                (43.00, -77.50, 1.1),   # Rochester
                (43.00, -78.75, 1.1),   # Buffalo
            ),
        ),
        Grid(
            "ISNE", "ISO New England", "The six New England states", "America/New_York",
            (
                (42.25, -71.25, 4.9),   # Boston
                (41.75, -71.50, 1.7),   # Providence
                (41.75, -72.75, 1.2),   # Hartford
                (41.50, -73.00, 1.8),   # New Haven and Bridgeport
                (42.25, -71.75, 0.9),   # Worcester
                (43.00, -71.50, 0.4),   # Manchester, New Hampshire
                (43.75, -70.50, 0.5),   # Portland, Maine
            ),
        ),
    ]
}
