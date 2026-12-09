FROM node:20-alpine AS base

WORKDIR /app

COPY frontend/package.json ./

RUN npm install --legacy-peer-deps

COPY frontend/ ./

EXPOSE 3000

ENV PORT=3000
ENV HOSTNAME="0.0.0.0"

CMD ["npm", "run", "dev"]
