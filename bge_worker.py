"""BGE process protocol. Model loading/inference occur only in this child."""

from __future__ import annotations

import json
import os
import sys
from contextlib import redirect_stdout


def main():
    embedding = reranker = None
    config = {}
    for line in sys.stdin:
        message = json.loads(line)
        try:
            arguments = message["arguments"]
            with redirect_stdout(sys.stderr):
                if message["operation"] == "initialize":
                    os.environ['HF_HUB_OFFLINE'] = '1'
                    os.environ['TRANSFORMERS_OFFLINE'] = '1'
                    from FlagEmbedding import BGEM3FlagModel, FlagReranker

                    from memory_providers import BGEEmbedding, BGEReranker

                    config = arguments
                    embedding = BGEM3FlagModel(config["embedding_path"], use_fp16=config["use_fp16"],
                                              devices=[config["device"]])
                    reranker = FlagReranker(config["reranker_path"], use_fp16=config["use_fp16"],
                                            devices=[config["device"]])
                    embedding_adapter = BGEEmbedding(embedding, model_id=config.get('embedding_model_id', 'BAAI/bge-m3'))
                    reranker_adapter = BGEReranker(reranker)
                    result = True
                elif message["operation"] == "embed":
                    result = embedding_adapter._encode(arguments['texts'])
                elif message["operation"] == "rank":
                    result = reranker_adapter._score(arguments['query'], arguments['texts'])
                else:
                    raise ValueError("Unknown inference operation")
                if callable(getattr(result, "tolist", None)):
                    result = result.tolist()
            response = {"id": message["id"], "result": result}
        except Exception as error:
            from execution_evidence import exception_facts
            from model_input_contracts import ModelInputError
            response = {"id": message["id"], "error": error.envelope() if isinstance(error, ModelInputError)
                        else exception_facts(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
