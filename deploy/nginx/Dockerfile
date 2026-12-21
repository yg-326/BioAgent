ARG NODE_IMAGE=node:24-alpine
ARG NGINX_IMAGE=nginx:1.28-alpine
FROM ${NODE_IMAGE} AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src ./src
COPY frontend/public ./public
COPY frontend/scripts/license-notices.mjs ./scripts/license-notices.mjs
RUN npm run build && test -z "$(find dist -name '*.map' -print -quit)"
FROM ${NGINX_IMAGE}
ARG BIOAGENT_UID=10001
ARG BIOAGENT_GID=10001
RUN addgroup -g ${BIOAGENT_GID} bioagent \
    && adduser -D -H -u ${BIOAGENT_UID} -G bioagent bioagent \
    && sed -i 's/^user .*;/user bioagent;/' /etc/nginx/nginx.conf
COPY --from=frontend /frontend/dist/ /usr/share/nginx/html/
COPY deploy/product.nginx.conf.template /etc/nginx/templates/default.conf.template
COPY deploy/product-locations.inc.template /etc/nginx/templates/product-locations.inc.template
