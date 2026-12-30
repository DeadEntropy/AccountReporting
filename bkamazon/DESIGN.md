# bkamazon

A card statement says `AMAZON MKTPL*...`: how much, not what. `bkamazon` pulls the purchase history of one or more
Amazon accounts into files, once a day before the build, so that a later step can replace each Amazon charge by what
was bought. This package only pulls; the build doesn't use the files yet.

- `client.py`: the only module that talks to Amazon (through the `amazon-orders` library, read-only).
- `pull.py`: the pull and its rules. `store.py`: the files. `scheduler.py`: `serve`. `login.py`: the sign-in.
- `config.py`: `config/bkamazon.ini` and the two folders.

## Decisions

- **Its own container**, not the Plaid pipeline's: a third-party library that reads web pages has no business next to the
  bank tokens, and a failure here can't stop the daily build.
- **The session is a login to the account.** It stays on the server's own disk (`BKAMAZON_SESSIONS`), owner-only, never
  on the share. No password is stored. When Amazon ends a session, `status` says `needs sign-in`.
- **No captcha solving, no paid solver:** a challenge is reported like an expired session.
- **Kept to what is needed:** item names, prices and card payments; no address, recipient or link.
- **Item names are private:** they are in `orders.json` only, never in a log, an error or the command output.

## The library

`amazon-orders` (and `amazon-auth`, its sign-in part, same author) is unofficial, and code with a signed-in session could
do anything on the account. So:

- both are pinned to exact versions in `setup.py`. Before raising one, read the changes between the two releases,
  looking for new hosts, new dependencies and new uses of the cookies;
- no password or one-time-code secret is ever given to it;
- the container has nothing else to give away: no bank token, no other mount. Where possible, also let it reach
  `amazon.com` only (an internal network plus a proxy with that one site allowed).

## Running it

    docker build -f Dockerfile.amazon --target pull  -t account_reporting_amazon .
    docker build -f Dockerfile.amazon --target login -t account_reporting_amazon:login .

    # once, before the first run: the containers run as uid 10001, and Docker would create a missing folder as root
    sudo install -d -o 10001 -m 700 <sessions>      # on the server's own disk
    mkdir <share>/amazon                            # writable by uid 10001 (on a network share: by its mount's user)

    docker run --rm -it --shm-size 1g -p 127.0.0.1:6080:6080 -v <sessions>:/sessions -v <config>:/app/config:ro \
        account_reporting_amazon:login login <account>
    docker run -d -v <sessions>:/sessions -v <config>:/app/config:ro -v <share>/amazon:/amazon account_reporting_amazon

Then `bkamazon status` and `bkamazon pull [account]` in the running container.
