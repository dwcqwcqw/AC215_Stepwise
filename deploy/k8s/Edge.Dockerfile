FROM nginx:1.28-alpine
COPY edge.conf.template /etc/nginx/templates/default.conf.template
RUN STEPWISE_INTERNAL_IP=127.0.0.1 /docker-entrypoint.sh nginx -t
