# Security

## Reporting a vulnerability

Please report security problems privately, through GitHub: on the
repository's **Security** tab, choose **Report a vulnerability**. Don't open
a public issue for them.

Reports are handled on a best-effort basis by the maintainer. You can expect
an acknowledgement, and a fix or an explanation, as soon as practical.

## Supported versions

Only the latest release, and `main`, receive fixes.

## Scope

kktone reads solver output and plays sound. Its one way of running other
programs is `kktone run`, which starts exactly the command you give it, with
no shell. Running a command you don't trust through `kktone run` is the same
as running it yourself.
