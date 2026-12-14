"""`python -m hvac house ...`: the Your house page from the command line.

* ``house locate "<address, map link or coordinates>"``: find the house (an address is looked up with OpenStreetMap),
  store its location, and list the buildings around it with their OpenStreetMap numbers.
* ``house pick <osm_way_id> [--front DEGREES]``: use that building's outline for the walls; the front defaults to the
  wall facing the nearest street.
* ``house front <DEGREES>``: make another wall the front (or, with no building picked, square the walls to it).
* ``house horizon [--clear]``: read the hills around the house from PVGIS (``--clear``: flat land again).
* ``house show``: what is stored.
"""
from __future__ import annotations

import argparse

from hvac import config, db
from hvac.house import geo, house, lookup


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("action", choices=["locate", "pick", "front", "horizon", "show"])
    p.add_argument("value", nargs="?", help="locate: the address/link/coordinates; pick: the way number; front: degrees")
    p.add_argument("--front", type=float, default=None, help="pick: the front wall's bearing instead of the street side")
    p.add_argument("--clear", action="store_true", help="horizon: forget it (flat land)")


def _print_buildings(area: dict) -> None:
    if not area["buildings"]:
        print("No building outlines are mapped here. Set the front by hand: python -m hvac house front DEGREES")
        return
    print("Buildings nearby (pick yours with: python -m hvac house pick NUMBER):")
    for b in area["buildings"]:
        mark = "  <- best match" if b["id"] == area["suggested"] else ""
        front = f", front {b['front']:g} ({geo.compass_name(b['front'])})" if b["front"] is not None else ""
        street = f" toward {b['street']['name']}" if b["street"] and b["street"]["name"] and front else ""
        print(f"  {b['id']}: {b['label']}, {b['area_ft2']} sq ft, {b['distance_m']:.0f} m away, walls "
              f"{', '.join(f'{w:g}' for w in b['walls'])}{front}{street}{mark}")


def _recomputed(result: dict) -> None:
    if result.get("recomputed"):
        print(f"Sun data recomputed ({result['sun_rows']} weather rows, {result['days']} days); "
              f"{', '.join(result['refit'])} refit at the next nightly run.")


def run(args: argparse.Namespace) -> int:
    conn = db.connect()
    try:
        if args.action == "show":
            where = house.stored_location(conn)
            from hvac.weather import sun

            walls, profile = sun.house_geometry(conn)
            print(f"location: {'%.6f, %.6f' % where if where else 'not set'}")
            print(f"walls: {', '.join(f'{w:g}' for w in walls) if walls else 'compass (0, 90, 180, 270)'}")
            print(f"front: {config.get_setting(conn, house.FRONT_KEY) or 'not set'}")
            print(f"horizon: {'%d points' % len(profile) if profile is not None else 'flat (not read)'}")
            return 0
        if args.action == "locate":
            if not args.value:
                print('usage: house locate "ADDRESS, MAP LINK OR COORDINATES"')
                return 2
            found = geo.read_location(args.value)
            if found["kind"] == "address":
                print("Looking up the address with OpenStreetMap (only the address is sent).")
                candidates = lookup.geocode(found["query"])
                if not candidates:
                    print("OpenStreetMap found no match. Check the spelling and add the town and state, or give coordinates.")
                    return 1
                for i, c in enumerate(candidates):
                    print(f"  {'*' if i == 0 else ' '} {c['label']}")
                lat, lon = candidates[0]["lat"], candidates[0]["lon"]
            else:
                lat, lon = found["lat"], found["lon"]
            _recomputed(house.save_location(conn, lat, lon))
            print(f"Location stored: {lat:.6f}, {lon:.6f}")
            _print_buildings(lookup.buildings_near(lat, lon))
            return 0
        if args.action == "pick":
            try:
                way_id = int(args.value)
            except (TypeError, ValueError):
                print("usage: house pick OSM_WAY_NUMBER   (house locate lists them)")
                return 2
            area = lookup.building_by_id(way_id)
            b = area["buildings"][0]
            front = args.front if args.front is not None else (b["front"] if b["front"] is not None else b["walls"][0])
            result = house.save_house(conn, front=front, walls=b["walls"], lat=b["lat"], lon=b["lon"], area_ft2=b["area_ft2"])
            print(f"Stored building {way_id}: walls {', '.join(f'{w:g}' for w in b['walls'])}, front {result['front']:g} "
                  f"({geo.compass_name(result['front'])}), {b['area_ft2']} sq ft.")
            _recomputed(result)
            return 0
        if args.action == "front":
            try:
                value = float(args.value)
            except (TypeError, ValueError):
                print("usage: house front DEGREES   (0 north, 90 east, 180 south, 270 west)")
                return 2
            from hvac.weather import sun

            if sun.house_geometry(conn)[0] is not None:
                print(f"Front: {house.set_front(conn, value):g} degrees")
            else:
                result = house.save_house(conn, front=value)
                print(f"Front: {result['front']:g} degrees; walls squared to it")
                _recomputed(result)
            return 0
        # horizon
        if args.clear:
            _recomputed(house.clear(conn, "horizon"))
            print("Horizon cleared: the land is taken to be flat.")
            return 0
        where = house.stored_location(conn)
        if where is None:
            print("Find the house first: python -m hvac house locate ...")
            return 1
        print("Reading the horizon from PVGIS (only the coordinates are sent).")
        profile = lookup.horizon(*where)
        result = house.save_horizon(conn, profile)
        print(f"Horizon stored: {len(profile)} points, highest {max(h for _, h in profile):.1f} degrees.")
        _recomputed(result)
        return 0
    except (geo.LocationError, house.HouseError, lookup.LookupFailed) as exc:
        print(exc)
        return 1
    finally:
        conn.close()
