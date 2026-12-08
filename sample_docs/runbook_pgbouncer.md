# PgBouncer & PostgreSQL Connection Pool Runbook

## Overview
All production checkout microservices connect to PostgreSQL through PgBouncer in transaction pooling mode.

## Key Configuration Settings
- `pool_mode = transaction`
- `default_pool_size = 40`
- `max_client_conn = 500`
- `query_wait_timeout = 5` seconds

## Alerting Thresholds
- Trigger a **Warning** alert when active waiting clients exceed 25 for 2 minutes.
- Trigger a **Critical** page when `max_client_conn` utilization exceeds 85% or `cl_waiting` > 50.

## Remediation Checklist
1. Check `SHOW POOLS;` and `SHOW CLIENTS;` on the PgBouncer admin console.
2. Identify slow or unindexed queries via `pg_stat_activity` holding backend connections longer than 500ms.
3. Roll back offending application releases immediately if HTTP 504 timeouts exceed 1%.
4. Never raise `default_pool_size` above database `max_connections * 0.75` without SRE Lead approval.
