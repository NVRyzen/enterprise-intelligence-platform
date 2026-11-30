# Production Incident Response Runbook

This runbook describes how Acme engineering responds to production incidents for the Atlas, Beacon and Comet services.

## Severity Levels

SEV1 is a complete outage of a customer-facing service or confirmed data loss; the target time to acknowledge is 5 minutes and an incident commander must be assigned immediately. SEV2 is a major degradation affecting a significant share of customers, with a 15 minute acknowledgement target. SEV3 is a minor degradation or a failure with a workaround, acknowledged within 1 business hour.

## Roles

The incident commander (IC) coordinates the response, makes decisions and owns communication cadence. The operations lead drives technical mitigation. The communications lead posts updates to the status page every 30 minutes for SEV1 and every 60 minutes for SEV2. A scribe records the timeline in the incident document.

## First Fifteen Minutes

Declare the incident in the #incidents channel using the /incident command, which creates a dedicated channel and an incident document. Page the on-call engineer for the affected service through the paging system. Check the service dashboards for error rate, latency and saturation. If a deployment happened in the last two hours, the default first mitigation is to roll back that deployment.

## Database Failover

If the primary Postgres cluster for Atlas is unavailable for more than 3 minutes, the operations lead may initiate a failover to the standby replica using the failover pipeline. Failover requires approval from the incident commander and typically completes in under 90 seconds. After failover, verify replication lag on the new standby before closing the mitigation step.

## Post-Incident Review

Every SEV1 and SEV2 incident requires a blameless post-incident review within 5 business days. The review documents the timeline, root cause, contributing factors and action items with owners and due dates. Action items from SEV1 reviews must be completed within 30 days.
