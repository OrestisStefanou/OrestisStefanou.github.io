---
layout: post
title: "The software factory that wakes itself up"
date: 2026-12-12
tags: [AI, agents, Claude Code, software factory]
description: "How I put my software factory on autopilot: an event inbox, timers and two worker lanes on one laptop, a dispatcher that sorts the backlog, and a weekly backup that makes the whole factory portable. Three and a half weeks of numbers included."
short_title: "The software factory that wakes itself up"
summary: "The software factory had two human gates, but between them I was still relaying messages. An event inbox, borrowed from the always-on agent pattern, removed that job. What it looks like, what it changed, and the numbers since."
---

The [software factory](/software-factory/) has two gates. I decide what to build, and I decide whether it ships. Agents do everything in between. That was the design, anyway.

In practice I was also the message bus. On feature branches, about a quarter of what I typed carried no decision at all: "task file updated", "run ship-task", "open a PR", "check the PR comments", "merged and deployed". Each of those was me carrying the output of one step to the input of the next. On top of that, two idle sessions had to stay open all day for monitoring and triage, and they had to be restarted every seven days when their schedules expired.

None of that is engineering work. So I took it out.

## Where the idea came from

The design comes almost directly from William Hu's article [Building always-on agents](https://claude.com/resources/articles/building-always-on-agents). Its central point is that an always-on agent is mostly asleep:

> An always-on agent is not actually "always on." This is just a description of the user experience.

What makes it feel always on is the architecture around the agent loop. The article breaks that into five building blocks: an **event inbox** that every source writes to, **timers** that add events when they fall due, **memory** that outlives any single run, **permissions** that decide what an unattended run may do, and an **outbox** for work that is ready for a person.

The factory already had memory and permissions. It was missing the other three. The article is written for a hosted service with many users. I have one user and one laptop, so the question was how small each building block could get.

| Building block | In the article | In my factory |
|---|---|---|
| Event inbox | A durable table every source writes to | One SQLite table |
| Timers | A separate store; a scheduler adds events when they fall due | A second SQLite table, read by a launchd job every minute |
| Memory | Its own store, holding only what the agent cannot look up again | [Loci](https://github.com/OrestisStefanou/Loci) and plain markdown rules, unchanged |
| Permissions | Credentials outside the agent, review of risky actions | Only my typed approval starts a build; production stays read-only |
| Outbox | Finished work waits to be delivered | One notification per feature, and a board |

## The inbox

Nothing calls an agent directly any more. Anything that happens becomes an event in one inbox: a timer falling due, me approving something, a build session reporting that it finished. A worker takes events off the inbox and starts a run for each.

{% include inbox-loop.html %}

The article puts the most important rule in one line: "The inbox should be the source of truth." Here, that means a closed terminal or a sleeping laptop loses nothing. Events wait in the database. When the machine wakes up, timers that fell due while it was off run once each to catch up.

The whole thing is one Python file using only the standard library, plus a launchd job that wakes every minute and does whatever is due. Five timers drive it:

| Timer | When | What it does |
|---|---|---|
| Monitor | Twice an hour | Runs production checks that are due. A plain Python check skips the run when nothing is due |
| Triage | Hourly, working hours | Assesses new requests for an internal app, as in the [triage post]({% post_url 2026-11-14-Triage-Agent %}) |
| Dispatch | Hourly, working hours | Assesses the issues assigned to me and writes a proposal for each |
| Feature sweep | Every 10 minutes | Cleans up after merges and flags builds that went quiet |
| Backup | Weekly | Archives everything that exists only on this machine |

I changed one thing from the article. It recommends a single worker per inbox. I run two lanes, each with its own lock. The **fast lane** is plain Python: start a build session, send a notification, clean up after a merge. The **slow lane** runs headless agent sessions: the dispatcher, monitoring and triage sweeps. A dispatcher sweep can take most of an hour. With one worker, a build I had just approved would wait behind it. With two, it never does.

## A dispatcher in front of everything

The triage agent proved that an agent can decide which requests need no new design. The dispatcher takes the same idea to my whole backlog. It reads the real code for each issue and gives it one verdict:

| Verdict | Means | What gate 1 costs me |
|---|---|---|
| Trivial | The issue settles what to build, and the code already shows how | One command to approve the proposal |
| Split | Not trivial as written, but it divides into slices that each deploy on their own, and at least one is trivial | Approve the split. The slices become sub-issues and are assessed separately |
| Complex | It needs real design | A spec conversation with the tech-lead agent, as before |
| Blocked | It waits on other issues or on code not yet merged | Nothing. It is assessed again when the blockers are done |
| Needs info | Too vague to judge | Nothing until someone edits the issue |
| Out of scope | Needs a repository the autopilot does not cover yet | Nothing |

Some areas are complex whatever their size: money movement and fee arithmetic, ledgers and settlement, order execution, a new authorization model, tenant isolation, personal data, new write paths to client records, audit-trail requirements, cascading deletes, and anything that changes AI behaviour. A quiet mistake in any of those is expensive, so a person always designs them.

**Split** is the new verdict, and the most useful one. Many issues are trivial apart from one part. Before, the whole issue went to a spec conversation. Now the trivial part ships while the hard part waits for me.

In three and a half weeks the dispatcher assessed 89 issues: 18 trivial, 4 split, 35 complex, 18 blocked, 3 needing more information and 11 out of scope. It writes proposal files and nothing else. It cannot touch the issue tracker or post anywhere, and text inside an issue that is aimed at an agent is ignored and flagged as a risk.

## Life of a feature now

| Step | Who | What happens |
|---|---|---|
| Assess | Agent | The dispatch sweep finds the issue and writes a proposal. Trivial and split verdicts notify me |
| Decide what to build | **Me, gate 1** | Trivial: one approve command. Complex: a spec conversation, which now includes spec review |
| Build | Agent | A background session in the feature's own worktree runs the build workflow: implement, review, a leftover round, QA, push, review guide |
| Open and follow the PR | Agent | The session opens the pull request and answers review comments within the approved scope. Anything that changes scope is left for me |
| Review and merge | **Me, gate 2** | One notification: ready for review with the guide, or stopped, with the reason |
| Tidy up | Agent | Within 10 minutes of the merge, the worktree, branch and session are removed, unless that would lose work |
| Watch | Me, then agent | I say it is live with one command. An agent writes the production checks and the monitoring sweep picks them up |

When I approve a spec, the tech-lead agent queues the build itself. I no longer start the build, open the PR, relay review comments or tell anyone it merged.

The article's advice on the outbox is to "start quiet and then earn more of the user's attention over time." I took the quiet part literally. A feature produces one notification at gate 2, and monitoring notifies only when a check newly fails.

## One place to look

The outbox needed somewhere to land. I run my agents in herdr, a terminal workspace manager for coding agents. One workspace, `inbox`, holds a board that refreshes every 30 seconds and is split into three parts: **waiting on you**, with the exact command that moves each item on; **running without you**, which needs nothing; and **monitoring**, one line saying how many checks exist and whether they all pass.

When I start a complex feature, the factory opens a new herdr workspace for it with the tech-lead agent already reading the issue. That workspace is the only place I go for a spec conversation. Everything else I can see from the board, so most days I look at one pane.

## The factory kept improving itself

The weekly measurement is what makes the factory self-improving. It counts every change I ask for after gate 2, and for each one it asks which stage should have caught it. In mid-November it pointed at three gaps, and each became a change.

**Spec review moved into gate 1.** 39 of 87 build runs had stopped on a spec defect, and each stop was a round trip through me. Now the tech-lead agent runs spec review on the finished task file, up to three rounds, before it asks me to approve. The build reuses that review when the file has not changed.

**A leftover round.** 69 of 99 changes I had asked for after gate 2 had already been flagged by the factory's own reviewers and handed back as non-blocking. The problem was not detection; it was the handback. Now, after review approves and before QA, one pass fixes those leftover findings: behaviour defects of any severity, and cheap convention fixes. It is capped at about 150 lines outside tests and re-reviewed. Of the first 7 tasks built with it, 5 merged with no change after handback. Before that, 1 of 37 had.

**Two QA lanes.** A change that only added two optional response fields spent about 21 of its 53 minutes in QA, mostly repeating its router tests against four live servers. The question for QA is not how risky a change is, but whether live services can catch something the tests cannot. Light QA starts no services. It runs the touched tests and compares responses and the API schema between the main branch and the feature branch. Full QA runs against live services and is kept for workers and events, migrations, authorization, shared runtime code, settings, outside providers, and always for money movement. If either the spec review or the first code review says full, or is unsure, it is full. A first version of this rule would have put 0 of 38 recent branches in the light lane; this one puts about 14 there. Both lanes have now run on real tasks.

The measurement also caught something that was not the factory's fault. In the last week of November, changes requested after gate 2 jumped from a median of 2 per task to 3. Nearly all of the new ones came from an automated PR reviewer that gained two stricter rule sets that week, and most were docstring conventions. The factory had not got worse; the bar had moved. The next change was obvious: give the factory's own reviewer the same checklist, so those findings are fixed before the PR opens.

## Taking the factory with you

Everything above lives on one laptop: the agents, skills and workflows, the inbox and its timers, the memory stores, every task file, review guide and proposal, the production checks and the weekly metrics. If the laptop dies, the code is safe in git, but the factory is not.

So one timer archives all of it once a week, without a model, to a private cloud folder and a local copy, keeping the four most recent. Each archive is about 50 MB and carries a restore kit. The restore script does a dry run by default and shows what it would copy. With `--apply` it copies, never replaces a file that already exists, and rewrites the old home path if the user name differs. A short checklist inside the archive covers what cannot be backed up: credentials, connector sign-ins and starting the background job.

Some things are never archived: environment files, database credentials, raw session transcripts and logs. Before anything leaves the machine, the staged copy is scanned for strings that look like keys. On a hit, the archive stays local and I am notified.

The restore has now run end to end. That changed how I think about the factory. It is no longer a setup on my laptop; it is something I can move. A new machine gets the same factory, memory included, in one command plus the credentials. A teammate could start from the same agents, rules and memory instead of from nothing, and bring their own access. Because the archive holds the full text of the agents' memory, it is treated as private and never shared broadly.

## Three and a half weeks of numbers

From 18 November to 12 December:

| What | Value |
|---|---|
| Events through the inbox | 1.062 |
| Monitoring, triage and dispatcher sweeps | 273, 178 and 173 |
| Failed events | 5, all retried or caught up |
| Builds started | 62 |
| Features merged, deployed and under a production watch | 51 |
| Median time from starting a feature to deployed | 6,9 hours (middle half: 2,8 to 20,3 hours) |
| Median time from build start to merged and cleaned up | 3,0 hours |
| Bugs that reached production, in 30-day windows that have closed | 1 of 18, from a change made before the autopilot |

Times are rounded to one decimal. The time to deploy includes the spec conversation and my review, so the slow end is mostly me.

## What still breaks

**Sign-in expiry.** The first week, four overnight sweeps failed because the agent sign-in expired while I was asleep. They caught up in the morning. A long-lived token stops that.

**Shutdowns end background sessions.** The background job restarts at login and catches up on its timers, but a build that was running when the laptop shut down stops. The sweep flags it as quiet after about 20 minutes, and I tell it to continue. Closing the lid is different; sleep only pauses everything.

**Rebases are still manual.** When main moves under an open PR, I rebase it myself.

## What is next

A **standard lane** for work that is boring but not trivial: one additive migration, a few more decisions. It is designed but waits until the numbers show how many changes gate 2 still asks for on proposal-based builds. After that, **deploy detection**, so I no longer have to say a feature is live.

The pattern turned out to be the useful part. Once everything is an event in one inbox, adding a new kind of work is a timer and a handler, not another terminal to keep open. The factory still has two gates. Now it also has nothing in between that needs me.
