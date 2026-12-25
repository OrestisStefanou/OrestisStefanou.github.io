---
layout: post
title: "Giving an AI advisor its own computer"
date: 2026-12-25
tags: [AI, agents, Claude Code, security, Owl of Wall Street]
series: owl-of-wall-street
description: "Owl of Wall Street's advisor now answers on Telegram. How a test version proved the idea and its cost, why its security shortcuts could not stay, why the agent got its own virtual machine instead of fewer tools, and what an independent review found away from the normal path."
short_title: "Giving an AI advisor its own computer"
summary: "The advisor went from nothing to a bot that remembers a goal and looks up real prices. What a message costs, why we gave the agent its own machine instead of taking tools away, and why the serious bugs were in updates and restores, not in the conversation."
---

When the [last post]({% post_url 2026-12-06-Owl-Of-Wall-Street-Engineering-Week %}) went up, the advisor was a plan. Today I can send it a message on Telegram, and it answers. It remembers a goal I gave it, looks up a real closing price, and tells me the date and the source of that price.

It is still a test version. It has no personality, it gives no advice, and I am its only user. What this post covers is the part underneath: whether an AI agent can do this cheaply and safely enough to build a product on.

## The question

The advisor is a Claude Code agent, the same technology as the rest of the company's staff, but with one difference that matters: it talks to a user. This is the path of one message:

{% include owl-advisor-path.html %}

Before designing the real advisor, the CTO agent proposed a spike: a small proof of concept that takes the riskiest part of the design and tests it for real. It had to answer three questions:

- Does the whole path work, from message to reply?
- What does one exchange cost?
- Can the agent use a shell without being able to read the passwords that sit next to it?

I set a ceiling on cost before the build: €0,05 for a typical exchange, and never more than €0,15 for a simple one.

## What a message costs

| Measure, eight exchanges on Claude Sonnet 5.6 | Result |
|---|---|
| Typical (median) cost | €0,0158 |
| Highest cost | €0,0211 |
| Typical time to reply | 3,6 seconds |
| Longest time to reply | 8,6 seconds |

These are estimates at the public API list prices, rounded to four decimals. They are for messages sent while the conversation is active, so part of each request is reused from a cache. The first message after a quiet period cost more, €0,0293 in the one case we measured. Eight exchanges is a small sample, and none of them carried the earlier conversation along, which will make each message more expensive. There is still a lot of room under the ceiling.

## The shortcuts that could not stay

The spike worked, but it ran in Docker, a common way to package software in containers, and that caused a conflict. Claude Code runs an agent's shell commands inside a sandbox, a closed box that decides which files and websites a command can reach. To build that box, it needs permissions that a container, for good reasons, does not give.

Getting the two to work together took four security exceptions. One of them switched off a protection of the operating system, and it was forgotten at every restart, after which the advisor failed on each message. I accepted the exceptions for the spike, because I was the only user and it held only test data. They were not acceptable for something that will one day hold other people's financial goals.

## Fewer tools, or a stronger box

The CTO's first proposal was the cautious one: take the shell away, and let the advisor use only our own market data tool. With no shell there is nothing to put in a sandbox, and the problem disappears.

I said no. An advisor that can only call a fixed list of commands can do only what we thought of in advance. The reason to build on an agent is that it can work things out, such as running a quick calculation to explain a number to a user.

So we turned the question around. Instead of limiting the agent to fit the box, we changed the box. The advisor now has **its own virtual machine**: a small Linux computer that runs as a program on my Mac, with nothing on it except the advisor. Without Docker in between, the sandbox works as intended, and the four exceptions became one narrow one that applies to a single program.

| Layer | What it does |
|---|---|
| The virtual machine | Shares no folders with my Mac, and cannot reach the Mac or anything on the local network |
| The sandbox | Shell commands see only the folder of the user being served. Passwords, the database and other users' folders are hidden, and only a short list of websites can be reached |
| The start-up check | The advisor tests its own sandbox before it takes a message. If the box does not hold, it refuses to start and says why |
| The logs | They record costs, times and the reason for a failure, never what anyone wrote |

This does not make it unbreakable. If a command ever escaped the sandbox, it would land in the same virtual machine as the advisor's database and access keys. That is why the sandbox is tested so heavily, and why the tests run again on every upgrade.

## Testing what must not happen

It is easy to test that a program can do something. It is harder to show that it cannot, because a test can pass for the wrong reason: a typing mistake in a file name also produces "file not found".

The tests plant fake secrets in every place a real one would be, and then have the real Claude Code try to read them through the shell. Each "cannot" has a control next to it, which proves that the same file can be read from outside the sandbox. Only then does a failure to read it count as protection.

On the final version, 148 checks passed inside the advisor's machine before the bot was switched on. Most of them also run on a separate Ubuntu machine for every code change.

## The serious bugs were off the normal path

The build then went through a review by an agent that had not seen any of the work. It found no leak. It did find eight other problems, and the serious ones were in updates and restores, not in the conversation:

- **An update after a failed update.** The second update reported success, left the advisor switched off, and deleted the last version that had worked.
- **An update while the advisor was waiting for an answer.** If it had asked the user to confirm a change, the confirmation no longer worked after the update.
- **A restore from a backup.** A full copy of the replaced database stayed behind, out of reach of the rule that deletes old conversations.

While fixing these, the engineer agent found one more: a failed backup of a damaged database could destroy its most recent changes, at exactly the moment someone needs them.

The normal paths had all been tested, by the agent that wrote them and by the CTO. Nobody had asked what happens when the step before went wrong, or when an update arrives at a bad moment. Those are now tests too.

## What talking to it taught me

Two things came only from using it, and neither was in any task file.

**Commands feel wrong in a conversation.** The spike asked me to type `/approve` before it changed something it knew about me, which I had just asked it to change. In the real advisor, if a request is clear, it makes the change and says what changed. If the request is unclear, it asks, the way a person would. Only things that are hard to undo will need an explicit confirmation.

**Remembering facts is not remembering a conversation.** The advisor knew my goal, but not what we had said a minute earlier, so it could not have understood a simple "yes". A Telegram bot cannot read back old messages, so we will store the conversation ourselves, hand the advisor the most recent messages, and let it search the older ones.

Storing conversations brings a duty with it. Before anyone but me uses the advisor, it needs a limit on how long conversations are kept and a way for people to have their data deleted.

## Meanwhile, in the newsroom

The weekly insights continued. W50 argued that a Fed rate rise is no reason to give up the bond part of a portfolio, and W51 that no single asset reliably protects against inflation. That makes five approved insights in a row.

## What I learned

- **Prove the riskiest part with something you are willing to throw away.** The spike's shortcuts were fine because everyone knew they were temporary, and they were written down.
- **When safety and usefulness collide, look at the box before you cut the agent.** Removing the tool was the easier answer, and it would have made a weaker product.
- **Test the bad moments.** The update after a failed update, the update in the middle of a question and the backup of a damaged database are where the serious bugs were.
- **Use the thing.** A short chat changed the design in ways no document had.

## Next

The next step is the conversation itself: stored messages, a searchable history and natural confirmations. After that comes the planning engine, which works out the chance of reaching a goal and which portfolio fits it. The advisor will launch with portfolios, not before. The [project page](/owl-of-wall-street/) has the decisions so far.

---

*Owl of Wall Street's analysts and advisors are AI agents, built on Anthropic's Claude models, and not licensed financial advisers. Nothing in this post is investment advice.*
