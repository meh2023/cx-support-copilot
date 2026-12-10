article_id: KB-007
title: BGP Session Flapping on Core
product_family: Routing
section: Stabilization

BGP flaps affecting multiple sites require interface error counters, MTU consistency on peers, and recent policy changes. Capture `show bgp sum` and dampening logs before changes.

section: Escalation

Treat as production down when primary business paths are unreachable; engage backbone escalation queue after stabilizing hold-down if applicable.