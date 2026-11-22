"""
Command-line access to the recommender and trip planner (no web browser needed).

    python -m recsys.cli recommend --city Yogyakarta --interests culture,nature --user 5 --top 8
    python -m recsys.cli plan --city Bandung --days 2 --budget 800000 --interests nature
    python -m recsys.cli plan --city Lahore --days 2 --budget 60000 --start-date 2026-12-01
"""

import argparse
import sys

from recsys.service import PlanningError, TripPlanningService


def _payload(args):
    return {"city": args.city, "interests": args.interests, "user_id": args.user, "days": args.days,
            "budget": args.budget, "budget_currency": args.currency, "start_date": args.start_date,
            "travel_style": args.style, "display_currency": args.display_currency}


def main(argv=None):
    p = argparse.ArgumentParser(prog="recsys.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("recommend", "plan"):
        s = sub.add_parser(name)
        s.add_argument("--city", required=True)
        s.add_argument("--interests", default="", help="comma separated, e.g. culture,nature")
        s.add_argument("--user", default=None, help="user id from the dataset (1-300); omit for a new traveller")
        if name == "recommend":
            s.add_argument("--top", type=int, default=10)
        else:
            s.add_argument("--days", default="3")
            s.add_argument("--budget", required=True)
            s.add_argument("--currency", default=None, help="budget currency (default: the destination's currency)")
            s.add_argument("--start-date", default="")
            s.add_argument("--style", default="balanced")
            s.add_argument("--display-currency", default="USD")
    args = p.parse_args(argv)

    try:
        service = TripPlanningService.from_project()
        if args.command == "recommend":
            out = service.recommend({"city": args.city, "interests": args.interests, "user_id": args.user})
            print(f"Mode: {out['mode']}  ({out['currency']})")
            for n, r in enumerate(out["recommendations"][:args.top], 1):
                print(f"{n:>2}. {r['name']}  score={r['score']:.2f}  price={r['price_local']:,.0f}  | {r['why']}")
        else:
            out = service.plan(_payload(args))
            b = out["budget"]
            print(f"{out['city']}: budget {b['total']:,.0f} {out['currency']}, attractions planned {b['planned_activities']:,.0f}")
            for d in out["itinerary"]["days"]:
                w = d["weather"]
                print(f"\nDay {d['day']} {d['date'] or ''}  [{w.get('description', 'n/a')}]")
                for s in d["stops"]:
                    print(f"  {s['start']}-{s['end']}  {s['name']}  ({s['cost']:,.0f})")
                if not d["stops"]:
                    print(f"  {d['note']}")
            for note in out["notes"] + out["itinerary"]["warnings"]:
                print("Note:", note)
    except PlanningError as error:
        print(f"Error: {error}")
        return 1
    for note in (out.get("notes") if args.command == "recommend" else []):
        print("Note:", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
