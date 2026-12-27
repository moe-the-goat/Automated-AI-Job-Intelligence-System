"""Offline comparison of rendered prompt bytes and embedding inputs. No real AI or boards."""
import logging
from QA.regression.test_discovery_delivery import simulate
from pipeline.core_embedding import JOB_TEXT_MAX_CHARS


def usage(count, enabled):
    config, _ = simulate(count, enabled)
    primary, secondary = config["provider_inputs"]
    prompts = [request.args[0] for request in primary + secondary]
    candidates = config["attach_similarity"].call_args.args[0]
    texts = [f"{row.title}\n\n{row.description[:JOB_TEXT_MAX_CHARS]}".strip()
             for row in candidates.itertuples()]
    return dict(primary=len(primary), secondary=len(secondary),
                prompt_bytes=sum(len(prompt.encode()) for prompt in prompts),
                embedding_inputs=len(texts), embedding_bytes=sum(len(value.encode()) for value in texts))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    for size in (7,35,60,65):
        for enabled in (False,True):
            print(size, enabled, usage(size,enabled))
