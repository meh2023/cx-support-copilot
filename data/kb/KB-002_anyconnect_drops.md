article_id: KB-002
title: AnyConnect Session Stability
product_family: Secure Connect VPN
section: Symptom Patterns

Frequent disconnects at a fixed interval may indicate DTLS MTU issues, idle timeout mismatch, or local security software inspection. Collect DART bundle and correlate with concentrator logs.

section: Recommended Actions

Adjust MTU/clamp settings per client OS guide. Verify keepalive and dead peer detection timers align between head-end and profile policy.