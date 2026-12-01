"""Generate resumable event shards and preserve complete signed observations."""

from collections import Counter
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import traceback

from . import pipeline
from .analysis.ledger import fields, vector
from .hard.lookup import HardTables
from .io.events import read, save


def physical_response(point, config, key):
    """Reduce one original draw, with all its signed conditional responses."""
    result = read(point / "RESULT.json")
    requests = {r["key"]: r for r in read(point / "REQUESTS.json")}
    responses = read(point / "RESPONSES.json")
    histories, fragments = (config["shower"][k] for k in ("histories", "fragments"))
    usage = Counter(r["state"] for r in responses)
    if (result["status"], result["key"]) != ("COMPLETE", key) or usage != dict.fromkeys(requests, histories):
        raise ValueError("An original draw has incomplete shower histories")

    size = len(fields(config["measurement"]))
    components = {name: [Decimal(0)] * size for name in ("Sq", "Sg", "H")}
    errors, missing = [Decimal(0)] * size, [Decimal(0)] * size
    closure = shell = 0.
    stats = Counter()
    with localcontext() as context:
        context.prec = 110
        for response in responses:
            request = requests[response["state"]]
            kind = request["kind"]
            sector = kind if kind in ("Sg", "H") else "Sq"
            terms = [*request["terms"], *response.get("terms", [])]
            norm = histories * fragments
            weight = sum(Decimal(t["weight"]) for t in terms) / norm
            radius = sum(Decimal(t["error"]) for t in terms) / norm
            if len(response["records"]) != fragments:
                raise ValueError("A shower history has incomplete fragmentation")
            first = response.get("matching")
            if first is not None:
                stats["born_first_" + first["first"][0]] += 1
            if sector == "Sg" and response["shower"] is not None:
                stats["gluon_shower_branches"] += response["shower"]["native_F"]
            for record in response["records"]:
                stats["conditional_response_records"] += 1
                check = record["physical"]
                obs = vector(record["counts"])
                if check is not None:
                    stats["physical_hadron_records"] += 1
                    closure = max(closure, float(check["closure"]))
                    shell = max(shell, float(check["shell"]))
                elif record["kind"] in ("LUND_THRESHOLD", "FIXED_FAKE_BUDGET", "EMPTY_PHYSICAL_SUPPORT") and not any(obs):
                    stats[record["kind"]] += 1
                else:
                    raise ValueError("An incomplete response cannot contribute a physical zero")
                bound = record.get("observable_upper", [0] * size)
                if len(obs) != size or len(bound) != size:
                    raise ValueError("Fragmentation counts or bounds do not match the configured observable bins")
                for i, (n, b) in enumerate(zip(obs, bound)):
                    components[sector][i] += weight * int(n)
                    lost = (abs(weight) + radius) * Decimal(str(b))
                    errors[i] += radius * int(n) + lost
                    missing[i] += lost
        signed = [sum(col) for col in zip(*components.values())]
    if stats["physical_hadron_records"] != result["hadron_records"]:
        raise ValueError("Hadron response counts differ from their receipt")
    return dict(values=list(map(float, signed)), errors=list(map(float, errors)),
                components={k: list(map(float, v)) for k, v in components.items()},
                closure=closure, shell=shell, stats=stats, support_zero=result["support_zero"],
                missing_response_radius=list(map(float, missing)))


def completed_rows(path, *, recover=False):
    """Read the journal, discarding a partial final line only during a locked resume."""
    rows = {}
    if not path.exists():
        return rows
    with path.open("r+b" if recover else "rb") as journal:
        while line := journal.readline():
            if not line.endswith(b"\n"):
                if not recover:
                    raise ValueError("An event shard has an interrupted final record")
                journal.seek(-len(line), os.SEEK_CUR)
                journal.truncate()
                break
            row = json.loads(line)
            if row["index"] in rows:
                raise ValueError("Duplicate original draw in the event ledger")
            rows[row["index"]] = row
    return rows


def events(run, lane):
    import fcntl

    run, config = pipeline.open_run(run)
    plan = read(run / "PLAN.json")
    if (plan["mc_matching"], plan["shower_sequence"]) != (pipeline.MATCHING, pipeline.SHOWER_SEQUENCE):
        raise ValueError("Prepare a new run with the current matching and shower sequence")
    if not 0 <= lane < read(run / "PREPARED.json")["lanes"]:
        raise ValueError("The event shard index is outside the requested bank")
    pipeline.activate(run, config)
    folder = run / "events"
    folder.mkdir(exist_ok=True)
    with (folder / f"{lane:04}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process_shard(run, config, plan, lane)


def process_shard(run, config, plan, lane):
    folder = run / "events"
    log = folder / f"{lane:04}.jsonl"
    done = folder / f"{lane:04}.done.json"
    if done.is_file():
        return
    draws = read(run / "draw_shards" / f"{lane:04}.json")
    previous = completed_rows(log, recover=True)
    tables = HardTables(run / "input_tables", config)
    failed = []
    with log.open("a", buffering=1, encoding="utf-8") as ledger:
        for draw in draws:
            key, index, pdg = draw["key"], draw["global_index"], draw["pdg"]
            if index in previous:
                if previous[index]["key"] != key:
                    raise ValueError("A resume record belongs to a different draw")
                continue
            pdf = tables.coefficient_evaluator(pdg).pdf
            with TemporaryDirectory(prefix="cgc-mgbw-", dir=os.environ.get("SLURM_TMPDIR")) as temp:
                work = Path(temp)
                try:
                    pipeline.point(work, config, draw, plan, tables, pdf)
                    row = physical_response(work / "points" / key, config, key)
                except Exception as error:
                    failed.append(key)
                    keep = run / "failures" / f"{lane:04}"
                    keep.mkdir(parents=True, exist_ok=True)
                    attempt = f"{key}-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
                    shutil.make_archive(str(keep / attempt), "gztar", root_dir=work)
                    save(keep / (attempt + ".json"), dict(message=str(error), traceback=traceback.format_exc()))
                    continue
            ledger.write(json.dumps(dict(index=index, key=key, **row), allow_nan=False,
                                    separators=(",", ":")) + "\n")
    if failed or len(completed_rows(log)) != len(draws):
        raise RuntimeError(f"Shard {lane} is incomplete. Finished draws and failure records were retained.")
    save(done, dict(shard=lane, draws=len(draws)))
    print(f"Event shard {lane}: {len(draws)} completed", flush=True)
