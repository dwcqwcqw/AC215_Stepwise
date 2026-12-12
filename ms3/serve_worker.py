"""JSON-line model worker, reached only through the API process's private pipes."""
import contextlib
import json
import os
import sys

os.environ.pop('MS3_WORKER_PYTHON', None)

from shared.research_scorer import ResearchInputTooLong, score


def main():
    for line in sys.stdin:
        try:
            request = json.loads(line)
            # Keep third-party library progress output out of the private response pipe.
            with contextlib.redirect_stdout(sys.stderr):
                result = score(request['prompt'], request['essay'])
            response = {'ok': True, 'result': result}
        except ResearchInputTooLong:
            response = {'ok': False, 'error': 'input_too_long'}
        except Exception as error:
            print(json.dumps({'event': 'research_worker_error', 'type': type(error).__name__}), file=sys.stderr)
            response = {'ok': False, 'error': 'model_unavailable'}
        print(json.dumps(response), flush=True)


if __name__ == '__main__':
    main()
