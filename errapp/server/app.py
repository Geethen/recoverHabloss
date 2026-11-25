"""errapp local GPU tile server (aiohttp).

    ERRAPP_LOCAL=/var/tmp/errapp python -m errapp.server.app --port 8765

FastAPI/uvicorn are not installed in the geo env; aiohttp is, so it is used."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re

from aiohttp import web

from . import tiles as T
from .engine import PRIO_REQUEST, REPO, Engine

_LOCAL = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")


@web.middleware
async def cors(request, handler):
    origin = request.headers.get("Origin", "")
    if request.method == "OPTIONS":
        resp = web.Response(status=204)
    else:
        try:
            resp = await handler(request)
        except web.HTTPException as exc:
            resp = exc
    if _LOCAL.match(origin):
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Methods"] = "GET, HEAD, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "*"
        resp.headers["Access-Control-Expose-Headers"] = "Content-Length, Content-Range, Accept-Ranges, X-Tile-Id, X-Tile-Cache, X-Tile-Timings"
    return resp


def _tile_info(eng: Engine, tile: T.Tile) -> dict:
    return {
        "id": tile.id, "cog": tile.cog.id, "epsg": tile.cog.epsg,
        "zone": f"{tile.zone}N" if tile.cog.epsg // 100 == 326 else f"{tile.zone}S",
        "block_row": tile.by, "block_col": tile.bx, "size_px": T.BLOCK, "resolution_m": T.RES,
        "bounds_utm": list(tile.bounds_utm), "bounds_lonlat": eng.bounds_lonlat(tile),
        "transform_north_up": list(tile.transform), "status": eng.status(tile),
        # SW, NW, NE, SE in lon/lat: the tile is a rotated quad on a web map, not its bbox
        "corners_lonlat": eng.corners_lonlat(tile),
    }


async def tile_at(request):
    eng: Engine = request.app["engine"]
    try:
        lon, lat = float(request.query["lon"]), float(request.query["lat"])
    except (KeyError, ValueError):
        raise web.HTTPBadRequest(text="lon and lat are required numbers")
    try:
        tile = await eng.tile_at(lon, lat)
    except LookupError as exc:
        raise web.HTTPNotFound(text=str(exc))
    return web.json_response(_tile_info(eng, tile))


async def tile_info(request):
    """The ``tile_at`` body for a tile id (a viewer restoring ``?tile=`` has only the id)."""
    eng: Engine = request.app["engine"]
    return web.json_response(_tile_info(eng, await _tile_of(request)))


async def tiles_around(request):
    """The tile holding (lon, lat) and its 8 neighbours, as ``tile_at`` bodies.
    ``centre`` is the id of the first; this is what the viewer outlines below z 14."""
    eng: Engine = request.app["engine"]
    try:
        lon, lat = float(request.query["lon"]), float(request.query["lat"])
    except (KeyError, ValueError):
        raise web.HTTPBadRequest(text="lon and lat are required numbers")
    try:
        tile = await eng.tile_at(lon, lat)
        nbs = await eng.neighbour_tiles(tile)
    except LookupError as exc:
        raise web.HTTPNotFound(text=str(exc))
    return web.json_response({"centre": tile.id, "tiles": [_tile_info(eng, t) for t in [tile, *nbs]]})


def queue_aois(patches: bool = False) -> dict:
    """name -> (west, south, east, north): ``infer_nature4.EXTRA_AOIS`` (xian_slide4 and the
    cov_p00xx patches), then oslo. ``infer_nature4.main`` adds the rows of
    ``data/patches/patches.parquet`` to EXTRA_AOIS when run with ``--patches``; here that
    is the opt-in ``patches=1`` (100 random-pilot patches) so the default queue stays short."""
    import infer_nature4 as N
    from infer_cities import CITY_AOIS
    out = {k: tuple(v) for k, v in N.EXTRA_AOIS.items()}
    out["oslo"] = tuple(CITY_AOIS["oslo"])
    if patches:
        import pandas as pd
        pt = pd.read_parquet(REPO / "data" / "patches" / "patches.parquet")
        for r in pt.itertuples():
            out.setdefault(r.patch_id, (r.west, r.south, r.east, r.north))
    return out


async def queue_get(request):
    """The patch queue expanded to tiles: ``{patches: [{patch_id, bbox, tiles: [tile info]}], entries}``,
    ``entries`` being the flat ``{patch_id, tile}`` list. A tile shared by two patches appears under
    both (the client counts it once). Tiles come from an exact bbox-polygon x block-grid
    intersection (``Engine.tiles_for_bbox``); that structure is cached, **status is read per request**."""
    eng: Engine = request.app["engine"]
    use_pilot = request.query.get("patches") == "1"
    cache = request.app["queue_cache"]
    async with request.app["queue_lock"]:                 # one cold build, however many clients ask
        if use_pilot not in cache:
            built = []
            for pid, bbox in queue_aois(use_pilot).items():
                built.append((pid, list(bbox), [t.id for t in await eng.tiles_for_bbox(bbox)]))
            cache[use_pilot] = built
    patches, entries = [], []
    for pid, bbox, ids in cache[use_pilot]:
        patches.append({"patch_id": pid, "bbox": bbox, "tiles": [_tile_info(eng, T.parse_tile_id(i)) for i in ids]})
        entries += [{"patch_id": pid, "tile": i} for i in ids]
    return web.json_response({"patches": patches, "entries": entries})


async def _tile_of(request) -> T.Tile:
    eng: Engine = request.app["engine"]
    try:
        tile = T.parse_tile_id(request.match_info["tid"])
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))
    return tile


async def tile_get(request):
    eng: Engine = request.app["engine"]
    tile = await _tile_of(request)
    was_cached = eng.is_cached(tile)
    try:
        path = await eng.submit(tile, PRIO_REQUEST)
    except LookupError as exc:
        raise web.HTTPNotFound(text=str(exc))
    except asyncio.CancelledError:
        raise
    except Exception as exc:                                  # noqa: BLE001
        raise web.HTTPInternalServerError(text=f"{type(exc).__name__}: {exc}")
    job = eng.jobs.get(tile.id)
    t = asyncio.create_task(_prefetch(eng, tile))
    eng._bg.add(t)                                            # keep a reference until it is done
    t.add_done_callback(eng._bg.discard)
    try:
        os.utime(path)                                        # LRU: a served tile is recently used
    except OSError:
        pass
    return web.FileResponse(path, headers={
        "Content-Type": "image/tiff", "X-Tile-Id": tile.id,
        "X-Tile-Cache": "hit" if was_cached else "miss",
        "X-Tile-Timings": json.dumps(job.timings if job and not was_cached else {})})


async def _prefetch(eng: Engine, tile: T.Tile):
    try:
        await eng.prefetch_neighbours(tile)
    except Exception as exc:                                  # noqa: BLE001
        print(f"prefetch of {tile.id}'s neighbours failed: {exc}", flush=True)


async def tile_status(request):
    eng: Engine = request.app["engine"]
    tile = await _tile_of(request)
    j = eng.jobs.get(tile.id)
    body = {"id": tile.id, "status": eng.status(tile)}
    if j is not None and j.error:
        body["error"] = j.error
    return web.json_response(body)


async def legend(request):
    eng: Engine = request.app["engine"]
    return web.json_response({
        "model": "W1ac25", "model_sha256": eng.manifest["sha256"], "seeds": eng.manifest["seeds"],
        "precision": eng.precision,
        "bands": [{"band": 1, "name": "nine-class code"}, {"band": 2, "name": "four-class code"}]
                 + [{"band": 3 + i, "name": f"P({c}) x 250"} for i, c in enumerate(eng.names9)],
        "nodata": 255,
        "nine": {"codes": {str(i): c for i, c in enumerate(eng.names9)},
                 "colors": {c: eng.colors9[c] for c in eng.names9}},
        "four": {"codes": {str(i): c for i, c in enumerate(eng.names4)},
                 "colors": {c: eng.colors4[c] for c in eng.names4}},
        "note": "Codes follow the sorted class list (nine) / LEVEL order (four), never palette order. "
                "Nature -> Logged is folded into Nature -> Nature."})


async def health(request):
    eng: Engine = request.app["engine"]
    return web.json_response({"ok": True, "model_sha256": eng.model_hash,
                              "load": eng.timings_load, "precision": eng.precision, "queue": eng.queue_size})


async def _on_startup(app):
    if not getattr(app["engine"], "_workers", None):      # one set of workers per engine
        app["engine"].open_io()


async def _on_cleanup(app):
    await app["engine"].close()


def make_app(engine: Engine) -> web.Application:
    app = web.Application(middlewares=[cors])
    app["engine"] = engine
    app["queue_cache"] = {}
    app["queue_lock"] = asyncio.Lock()
    app.add_routes([web.get("/tile_at", tile_at), web.get("/tiles_around", tiles_around),
                    web.get("/tile_info/{tid}", tile_info),
                    web.get("/queue", queue_get), web.get("/tile/{tid}", tile_get),
                    web.get("/tile/{tid}/status", tile_status), web.get("/legend", legend),
                    web.get("/health", health)])
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-prefetch", action="store_true")
    a = ap.parse_args()
    eng = Engine(prefetch_enabled=not a.no_prefetch)
    eng.load_model()
    eng.warmup()
    print(f"model W1ac25 {eng.model_hash} ready: {eng.timings_load}", flush=True)
    web.run_app(make_app(eng), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
