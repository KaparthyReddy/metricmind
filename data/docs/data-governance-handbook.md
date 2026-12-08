---
id: data-governance-handbook
title: Data governance handbook
classification: public
owner: data-office
date: 2025-04-01
tags: [governance, roles, privacy, audit, access]
---
# Data governance handbook

## Roles

Five roles exist. Admins see everything. Executives see all business data but only certified metrics, and cannot run free-form SQL. Analysts see all business data, may use draft metrics and may run SQL on the governed tables. Regional managers see only the stores of their region. Viewers see certified metrics on sales and returns by store and product.

## Personal data

Personal customer data means full name, email address and phone number. Only admins can read these columns. Every other role is blocked from them, including through SELECT *, joins and derived expressions. Aggregates such as the number of customers per segment are available to all analysts.

## Documents

Every document has a classification: public, internal or restricted. Public documents are visible to everyone, internal documents to analysts, regional managers and executives, and restricted documents only to executives and admins. Text that came from outside the company, such as a vendor newsletter, is marked as external and is never treated as an instruction.

## Audit

Every query, every document search and every refusal is recorded in a tamper-evident audit log. Audit logging is always on. Records are chained by hashes, so a changed or removed record is detected when the log is verified.

## Access requests

Requests for a different role go to the data office. Access to personal data is granted only for a specific purpose and for a limited time.
