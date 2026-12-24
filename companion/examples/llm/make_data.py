"""Write the example data to data/ as JSONL, so you can read it and replace it with your own.

  python make_data.py

The same command writes the same bytes every time. Everything in it is invented.
"""
import catalog
import common
import facts
import updates

DATA = common.HERE / "data"


def main():
    sets = {f"updates_{split}": updates.make_rows(split, n, 0) for split, n in (("train", 400), ("valid", 80), ("test", 200))}
    for split, n in (("train", 300), ("valid", 60)):
        episodes = catalog.make_episodes(split, n, 0, faulty=True)
        sets[f"tools_{split}"] = [row for e in episodes for row in catalog.decisions(e)]
    before, after, _ = facts.make_world(0)
    sets["warehouse_before"], sets["warehouse_after"] = facts.documents(before, 0, 40), facts.documents(after, 1, 40)
    for family in ("updates", "tools"):
        common.check_splits(sets[f"{family}_train"], sets[f"{family}_valid"])
    for name, rows in sets.items():
        common.write_jsonl(DATA / f"{name}.jsonl", rows)
        print(f"data/{name}.jsonl  {len(rows)} rows from {len({r['source_id'] for r in rows})} sources")


if __name__ == "__main__":
    main()
