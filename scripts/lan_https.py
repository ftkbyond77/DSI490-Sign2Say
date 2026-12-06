"""HTTPS for testing on phones in the local network (LAN), free and offline: browsers give the camera only to secure pages (https:// or
localhost), and iPhone Safari has no switch to allow http://192.168.x.x. This makes a private certificate authority (once) and a server
certificate for this PC's LAN addresses, into cache/lan-https/ (git-ignored; the CA key never leaves this PC).

  python scripts/lan_https.py                 # auto-detects the LAN IPv4 addresses (+ localhost); re-run when the PC's IP changes
  python scripts/lan_https.py --ip 192.168.2.37
  docker compose -f docker-compose.yml -f docker-compose-override/lan-https.yml up -d gateway
      → https://<IP>:8443/m/ (phone app, web build) · https://<IP>:8443/ (web) · the CA for the phone: http://<IP>:8080/lan-ca.crt

Phone, once: download lan-ca.crt and trust it (iPhone: Settings → General → VPN & Device Management → install the profile, then
Settings → General → About → Certificate Trust Settings → full trust; Android: Settings → Security → Encryption & credentials → Install a
certificate → CA certificate). The server certificate lasts 397 days (iOS rejects longer ones), the CA 10 years.
"""
from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

OUT = Path(__file__).resolve().parents[1] / "cache" / "lan-https"


def lan_ips():
    """IPv4 addresses of this PC that a phone on the same Wi-Fi could reach (no loopback, no link-local)."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:                                                    # the address used for the default route (the Wi-Fi / Ethernet one)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); ips.add(s.getsockname()[0]); s.close()
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


def save(path: Path, data: bytes):
    path.write_bytes(data)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", nargs="*", help="LAN IPv4 address(es) of this PC (default: auto-detect)")
    a = ap.parse_args()
    ips = a.ip or lan_ips()
    OUT.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)

    ca_key_p, ca_crt_p = OUT / "ca.key", OUT / "lan-ca.crt"
    if ca_key_p.exists() and ca_crt_p.exists():              # keep the CA: phones that trust it keep working after an IP change
        ca_key = serialization.load_pem_private_key(ca_key_p.read_bytes(), None)
        ca = x509.load_pem_x509_certificate(ca_crt_p.read_bytes())
    else:
        ca_key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ThaiSLM LAN test CA"), x509.NameAttribute(NameOID.ORGANIZATION_NAME, "ThaiSLM dev")])
        ca = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(ca_key.public_key())
              .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=3650))
              .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
              .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False, key_encipherment=False,
                                           data_encipherment=False, key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
              .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
              .sign(ca_key, hashes.SHA256()))
        save(ca_key_p, ca_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        save(ca_crt_p, ca.public_bytes(serialization.Encoding.PEM))

    key = ec.generate_private_key(ec.SECP256R1())
    sans = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    crt = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ips[0] if ips else "localhost")]))
           .issuer_name(ca.subject).public_key(key.public_key()).serial_number(x509.random_serial_number())
           .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=397))
           .add_extension(x509.SubjectAlternativeName(sans), critical=False)
           .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
           .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
           .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
           .sign(ca_key, hashes.SHA256()))
    save(OUT / "server.key", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    save(OUT / "server.crt", crt.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM))   # + chain
    print("addresses:", ", ".join(["localhost"] + ips))
    for ip in ips:
        print(f"  phone: http://{ip}:8080/lan-ca.crt (trust once) -> https://{ip}:8443/m/")


if __name__ == "__main__":
    main()
