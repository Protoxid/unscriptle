"""A key is for the service it belongs to: when an answer points to another host or to unencrypted http, it stays behind."""
import urllib.request
from urllib.parse import urlsplit


class KeepKeysHome(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        following = super().redirect_request(req, fp, code, msg, headers, newurl)
        before, after = urlsplit(req.full_url), urlsplit(newurl)
        if following is not None and (after.netloc != before.netloc or after.scheme != before.scheme):
            following.remove_header("Authorization")
        return following


def install() -> None:
    """For every urllib request of this process."""
    urllib.request.install_opener(urllib.request.build_opener(KeepKeysHome))
