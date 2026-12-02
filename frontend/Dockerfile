# The dashboard: built once for any deployment (it calls /api on its own origin and asks
# the service at run time how to sign in), served by nginx, which forwards /api.
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts
COPY . .
ENV VITE_API_BASE=
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
ENV PRISM_API_UPSTREAM=http://api:8000 \
    PRISM_DNS_RESOLVER=127.0.0.11
EXPOSE 8080
