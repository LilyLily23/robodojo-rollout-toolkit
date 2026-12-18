"""Apply small contextual changes to the current r1124 sources in memory."""


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise RuntimeError(f"capture overlay could not match stock source: {anchor[:120]!r}")
    return source.replace(anchor, replacement, 1)


def farm_source(source):
    source = replace_once(source, "actions = mc.infer(obs)",
                          "actions = _capture.infer(mc, obs, query_idx, step)")
    source = replace_once(
        source,
        '''        if RECORD and rec_chunks:
            np.savez_compressed(
                os.path.join(rec_dir, "chunks.npz"),
                chunks=np.asarray(rec_chunks, dtype=np.float64),
                query_step=np.asarray(rec_qsteps, dtype=np.int64),
                chunk_age=np.asarray(rec_ages, dtype=np.int64),
                score=np.asarray([np.nan if v is None else v for v in rec_score], dtype=np.float64),
            )''',
        '''        _capture.finish(ep_dir, rec_dir, ep, ACT_KEYS_ALL, rec_chunks, rec_qsteps, rec_ages, rec_score)''',
    )
    return replace_once(source, "\nsimulation_app.close()\n",
                        "\n_capture_publish()\nsimulation_app.close()\n")


def sim_source(source):
    source = replace_once(source, 'runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
                          'runtime=${CAPTURE_STOCK_SIM_RUNTIME:?}')
    return replace_once(source, 'gpu_state=$runtime/state/$host/$uuid',
                        'gpu_state=${CAPTURE_SIM_STATE_ROOT:?}/$host/$uuid')
