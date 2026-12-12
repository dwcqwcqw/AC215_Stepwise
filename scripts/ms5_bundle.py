"""Export only the verified Qdrant collection for the immutable production image."""
import json
from shared.corpus import validate_points
from shared.retrieval import active_index, database

index = active_index()
rows, offset = [], None
while True:
    batch, offset = database().scroll(index['collection'], limit=256, offset=offset, with_vectors=True)
    rows.extend(dict(id=str(p.id), vector=p.vector, payload=p.payload) for p in batch)
    if offset is None:
        break
validate_points(rows)
if any(len(p['vector']) != index['dimension'] for p in rows) or len(rows) != index['points']:
    raise ValueError('Index does not match the active manifest')
print(json.dumps(rows))
