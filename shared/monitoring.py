"""Structured HTTP completion logs without essay text, query strings or credentials."""
import json
import logging
import time
import uuid

logger = logging.getLogger('stepwise.requests')
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.propagate = False


class RequestMetricsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        started = time.monotonic()
        request_id = uuid.uuid4().hex
        status, completed = 500, False

        async def measured_send(message):
            nonlocal status, completed
            if message['type'] == 'http.response.start':
                status = message['status']
                message = {**message, 'headers': [*message.get('headers', []),
                           (b'x-request-id', request_id.encode())]}
            elif message['type'] == 'http.response.body' and not message.get('more_body', False):
                completed = True
            await send(message)

        try:
            await self.app(scope, receive, measured_send)
        finally:
            route = getattr(scope.get('route'), 'path', '<unmatched>')
            logger.info(json.dumps({'severity': 'ERROR' if status >= 500 else 'INFO',
                'event': 'http_request_completed', 'request_id': request_id,
                'route': route, 'method': scope.get('method'), 'status': status,
                'http_error': status >= 400, 'response_completed': completed,
                'latency_ms': round((time.monotonic() - started) * 1000)}))
