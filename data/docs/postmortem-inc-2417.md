---
id: postmortem-inc-2417
title: "Postmortem INC-2417: EMEA online checkout outage"
classification: internal
owner: platform-engineering
date: 2025-09-05
tags: [incident, checkout, emea, online, outage]
---
# Postmortem INC-2417: EMEA online checkout outage

## Summary

Between 12 August and 26 August 2025 the online checkout in the EMEA region (United Kingdom, Germany, France and the United Arab Emirates) failed for most customers. Online orders in EMEA ran about 55% below the expected level for those two weeks and stayed about 20% below expected during a partial recovery from 27 August to 2 September 2025. In-store sales were not affected.

## Impact

- Region and channel affected: EMEA online only. Stores, the marketplace channel and the other regions were unaffected.
- Duration: 15 days of severe impact (12 to 26 August) and 7 days of partial recovery (27 August to 2 September).
- Orders: roughly 55% fewer online orders than expected during the outage and roughly 20% fewer during the recovery.
- Paid search and social campaigns kept spending during the outage, so marketing efficiency for EMEA online looked weak in August.

## Timeline

- 12 August, 09:40 UTC: the certificate used by the payment token service expired. The automated rotation job had been failing silently for three weeks.
- 12 August: customers received payment errors at the last checkout step. Support tickets began to rise the same afternoon.
- 14 August: incident INC-2417 was declared after the errors were traced to the token service.
- 19 August: a temporary workaround restored checkout for a small share of customers.
- 26 August: new certificates were deployed and the failover region received full traffic.
- 27 August to 2 September: conversion recovered gradually while cached customer sessions expired.

## Root cause

The payment token service certificate expired because the rotation job failed without alerting anyone. A failover region existed, but its traffic weight was configured as zero, so it never took over.

## Follow-ups

- Alert on every certificate that expires in less than 30 days.
- Run quarterly failover game days that verify the traffic weights.
- Add a checkout conversion alert per region, so a drop is noticed within hours rather than days.
- Finance treats August 2025 EMEA online revenue as an outage period when comparing year over year.
