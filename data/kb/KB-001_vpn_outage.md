article_id: KB-001
title: VPN Concentrator Outage Triage
product_family: Secure Connect VPN
section: Initial Assessment

When all remote users fail to connect simultaneously, treat as Sev-1 availability. Verify concentrator cluster health, certificate expiry, and upstream ISP reachability. Check recent changes in firewall policies affecting UDP 443/ESP.

section: Escalation Criteria

Escalate to Tier 2 Engineering if redundant nodes are unhealthy or if outage exceeds 30 minutes without root cause. Document customer segment and user count impacted.