"""Pure-Python self-signed TLS certificate generator.

Phones only allow camera access on secure (https) pages, so the add-on serves the
tracker page over https. Blender's Python has no `cryptography` package, so this
module creates an RSA-2048 key and a self-signed X.509 v3 certificate using only
the standard library (big-integer maths + hand-written DER encoding).
"""

import base64
import datetime
import hashlib
import ipaddress
import os
import secrets

# ----------------------------------------------------------------------------- RSA

_SMALL_PRIMES = [p for p in range(3, 2000, 2) if all(p % d for d in range(3, int(p ** 0.5) + 1, 2))]


def _is_probable_prime(n, rounds=40):
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = secrets.randbelow(n - 3) + 2
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _gen_prime(bits, e):
    while True:
        c = secrets.randbits(bits) | (0b11 << (bits - 2)) | 1   # top two bits set -> n has full length
        if (c - 1) % e == 0:
            continue
        if _is_probable_prime(c):
            return c


def _gen_rsa(bits=2048, e=65537):
    while True:
        p = _gen_prime(bits // 2, e)
        q = _gen_prime(bits // 2, e)
        if p == q:
            continue
        n = p * q
        if n.bit_length() != bits:
            continue
        phi = (p - 1) * (q - 1)
        d = pow(e, -1, phi)
        return dict(n=n, e=e, d=d, p=p, q=q, dp=d % (p - 1), dq=d % (q - 1), qinv=pow(q, -1, p))


# ----------------------------------------------------------------------------- DER

def _len(n):
    if n < 0x80:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def _tlv(tag, content):
    return bytes([tag]) + _len(len(content)) + content


def _int(i):
    return _tlv(0x02, i.to_bytes(max(1, (i.bit_length() + 8) // 8), "big"))


def _seq(*items):
    return _tlv(0x30, b"".join(items))


def _set(*items):
    return _tlv(0x31, b"".join(items))


def _oid(dotted):
    parts = [int(x) for x in dotted.split(".")]
    out = bytearray([40 * parts[0] + parts[1]])
    for p in parts[2:]:
        chunk = [p & 0x7F]
        p >>= 7
        while p:
            chunk.append(0x80 | (p & 0x7F))
            p >>= 7
        out.extend(reversed(chunk))
    return _tlv(0x06, bytes(out))


_NULL = b"\x05\x00"


def _bits(b):
    return _tlv(0x03, b"\x00" + b)


def _octets(b):
    return _tlv(0x04, b)


def _utf8(s):
    return _tlv(0x0C, s.encode("utf-8"))


def _time(dt):
    if dt.year < 2050:
        return _tlv(0x17, dt.strftime("%y%m%d%H%M%SZ").encode())
    return _tlv(0x18, dt.strftime("%Y%m%d%H%M%SZ").encode())


def _pem(label, der):
    b64 = base64.b64encode(der).decode()
    lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
    return "-----BEGIN %s-----\n%s\n-----END %s-----\n" % (label, "\n".join(lines), label)


# ----------------------------------------------------------------------------- certificate

_SHA256_RSA = _seq(_oid("1.2.840.113549.1.1.11"), _NULL)


def _sign(key, data):
    digest_info = _seq(_seq(_oid("2.16.840.1.101.3.4.2.1"), _NULL), _octets(hashlib.sha256(data).digest()))
    k = (key["n"].bit_length() + 7) // 8
    em = b"\x00\x01" + b"\xff" * (k - len(digest_info) - 3) + b"\x00" + digest_info
    m = int.from_bytes(em, "big")
    # CRT signing
    s1 = pow(m, key["dp"], key["p"])
    s2 = pow(m, key["dq"], key["q"])
    h = (key["qinv"] * (s1 - s2)) % key["p"]
    s = s2 + h * key["q"]
    return s.to_bytes(k, "big")


def generate(cert_path, key_path, ips=(), common_name="Mobile Mocap (local)", days=800):
    """Create a key + self-signed certificate valid for `ips` and localhost."""
    key = _gen_rsa(2048)
    name = _seq(_set(_seq(_oid("2.5.4.3"), _utf8(common_name))))
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    validity = _seq(_time(now - datetime.timedelta(days=1)), _time(now + datetime.timedelta(days=days)))
    spki = _seq(_seq(_oid("1.2.840.113549.1.1.1"), _NULL), _bits(_seq(_int(key["n"]), _int(key["e"]))))

    san = [_tlv(0x82, b"localhost")]
    seen = set()
    for ip in list(ips) + ["127.0.0.1"]:
        try:
            packed = ipaddress.ip_address(ip).packed
        except ValueError:
            continue
        if packed not in seen:
            seen.add(packed)
            san.append(_tlv(0x87, packed))
    extensions = _seq(
        _seq(_oid("2.5.29.17"), _octets(_seq(*san))),                                # subjectAltName
        _seq(_oid("2.5.29.19"), _octets(_seq())),                                    # basicConstraints CA:false
        _seq(_oid("2.5.29.37"), _octets(_seq(_oid("1.3.6.1.5.5.7.3.1")))),           # extKeyUsage serverAuth
        _seq(_oid("2.5.29.15"), b"\x01\x01\xff", _octets(_tlv(0x03, b"\x05\xa0"))),  # keyUsage digitalSignature,keyEncipherment (critical)
    )
    tbs = _seq(
        _tlv(0xA0, _int(2)),                       # v3
        _int(secrets.randbits(63) | 1),            # serial
        _SHA256_RSA,
        name,
        validity,
        name,
        spki,
        _tlv(0xA3, extensions),
    )
    cert = _seq(tbs, _SHA256_RSA, _bits(_sign(key, tbs)))
    pkcs1 = _seq(*[_int(x) for x in (0, key["n"], key["e"], key["d"], key["p"], key["q"], key["dp"], key["dq"], key["qinv"])])

    os.makedirs(os.path.dirname(os.path.abspath(cert_path)), exist_ok=True)
    with open(cert_path, "w") as f:
        f.write(_pem("CERTIFICATE", cert))
    with open(key_path, "w") as f:
        f.write(_pem("RSA PRIVATE KEY", pkcs1))
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass


def ensure(folder, ips):
    """Return (cert, key) paths, regenerating when the PC's IP address is not covered."""
    cert = os.path.join(folder, "mocap_cert.pem")
    key = os.path.join(folder, "mocap_key.pem")
    meta = os.path.join(folder, "mocap_cert_ips.txt")
    want = sorted(set(ips))
    have = []
    if os.path.exists(meta):
        with open(meta) as f:
            have = [x.strip() for x in f.read().split() if x.strip()]
    if not (os.path.exists(cert) and os.path.exists(key) and set(want) <= set(have)):
        allips = sorted(set(want) | set(have))
        generate(cert, key, allips)
        with open(meta, "w") as f:
            f.write("\n".join(allips))
    return cert, key
