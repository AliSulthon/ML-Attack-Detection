import re
import json
from urllib.parse import parse_qsl, unquote, urlsplit
import pandas as pd
from typing import Dict, Any

class FeatureExtractor:
    """
    Extract request-level HTTP features for attack detection.

    The v0.2 model is trained on these raw features directly. Do not scale or
    select features outside this class unless the same transformer is shipped
    with the model.
    """

    # Suspicious patterns in paths
    SUSPICIOUS_PATTERNS = ['eval', 'exec', 'system', 'shell', 'cmd', 'bash', 'sql']
    
    # SQL injection patterns
    SQL_PATTERNS = [
        'union select', 'union', 'select', 'drop', 'insert', 'update',
        'delete', ' or ', "'or", '"or', '--', '/*', '*/',
        'sleep(', 'benchmark(', 'information_schema', 'xp_'
    ]

    XSS_PATTERNS = [
        '<script', '</script', 'javascript:', 'onerror=', 'onload=',
        'alert(', 'document.cookie', '%3cscript', '&lt;script'
    ]

    COMMAND_PATTERNS = [
        'cmd=', 'exec=', 'system(', 'shell_exec', 'passthru',
        '/bin/', 'bash', 'powershell', 'wget ', 'curl '
    ]

    TRAVERSAL_PATTERNS = ['../', '..\\', '%2e%2e', '%252e%252e']

    SENSITIVE_FILE_PATTERNS = [
        '/etc/passwd', 'boot.ini', 'win.ini', '.env', '/.git',
        'config.php', 'web.config'
    ]

    ADMIN_PROBE_PATTERNS = [
        'wp-admin', 'wp-login', 'phpmyadmin', 'adminer.php',
        '/manager/html', '/server-status'
    ]
    
    # Suspicious tools in user agent
    SUSPICIOUS_TOOLS = ['curl', 'wget', 'python', 'sqlmap']

    # Headers injected by the local mirror/proxy. They are transport metadata,
    # not part of the browser request shape the model should learn from.
    PROXY_HEADER_NAMES = {
        'x-original-uri',
        'x-real-ip',
        'x-forwarded-for',
        'x-original-ip',
        'x-original-method',
        'x-host',
        'x-forwarded-proto',
        'x-request-id',
    }
    
    # Code indicators in body
    CODE_KEYWORDS = ['<?php', 'shell_exec', 'base64', '<script', 'javascript:']

    # High-confidence signatures for request scanners and common web attacks.
    ATTACK_SIGNATURES = [
        'zaproxy', 'owasp zap', 'zap scanner', 'sqlmap', 'nikto', 'nmap',
        'union select', ' or 1=1', "' or '1'='1", '" or "1"="1',
        '../', '..\\', '%2e%2e', '%252e%252e',
        '<script', '%3cscript', 'javascript:',
        'cmd=', 'exec=', 'system(', 'shell_exec', '/etc/passwd',
        'wp-admin', 'phpmyadmin', '.env',
    ]

    SUSPICIOUS_ENCODED_TOKENS = [
        '%00', '%27', '%22', '%3c', '%3e', '%5c', '%2e',
        '%28', '%29', '%3b', '%23', '%2d%2d',
    ]

    def extract_from_raw(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract all 32 features from raw HTTP request data.
        
        Args:
            data: Dict with keys: path, query, body, headers, ip, timestamp (optional)
        
        Returns:
            Dict with all 32 engineered features
        """
        method = str(data.get("method", "GET")).upper()
        path, query = self._normalize_path_query(
            str(data.get("path", "")),
            str(data.get("query", "")),
        )
        body = str(data.get("body", ""))
        model_body = self._normalize_redacted_body(body)
        headers = self._parse_headers(data.get("headers", {}))
        model_headers = self._filter_model_headers(headers)
        timestamp = data.get("timestamp")

        features = {}
        payload_text = " ".join([path, query, model_body]).lower()
        raw_text = " ".join([payload_text, self._headers_to_text(model_headers)]).lower()
        decoded_payload_text = unquote(unquote(payload_text))
        decoded_text = unquote(unquote(raw_text))
        url_text = f"{path}?{query}".lower()
        decoded_url_text = unquote(unquote(url_text))

        features['method_encoded'] = self._encode_method(method)

        # URL/path features
        features['path_length'] = len(path)
        features['path_depth'] = path.count('/')
        features['path_special_chars'] = len(re.findall(r'[^\w/.-]', path))
        features['path_encoded_chars'] = path.count('%')
        features['query_length'] = len(query)
        features['query_param_count'] = query.count('&') + (1 if query and query != '' else 0)
        decoded_query_shape = unquote(query)
        features['query_special_chars'] = len(re.findall(r'[^\w&=.+\-\[\]/:]', decoded_query_shape))
        features['suspicious_path'] = sum(1 for p in self.SUSPICIOUS_PATTERNS if p.lower() in decoded_url_text)

        # Header features
        features['header_count'] = len(model_headers)
        user_agent = self._get_header(model_headers, 'User-Agent')
        features['user_agent_length'] = len(user_agent)
        features['suspicious_headers'] = self._check_suspicious_headers(model_headers)

        # Body features
        features['body_length'] = len(model_body)
        features['body_contains_code'] = 1 if any(kw in model_body.lower() for kw in self.CODE_KEYWORDS) else 0
        features['body_special_chars_ratio'] = len(re.findall(r'[^\w\s]', model_body)) / max(len(model_body), 1)

        # Attack-pattern features
        features['sql_injection_score'] = self._score_patterns(decoded_payload_text, self.SQL_PATTERNS)
        features['xss_score'] = self._score_patterns(decoded_payload_text, self.XSS_PATTERNS)
        features['command_injection_score'] = self._score_patterns(decoded_payload_text, self.COMMAND_PATTERNS)
        features['path_traversal_score'] = self._score_patterns(decoded_payload_text, self.TRAVERSAL_PATTERNS)
        features['sensitive_file_score'] = self._score_patterns(decoded_payload_text, self.SENSITIVE_FILE_PATTERNS)
        features['admin_probe_score'] = self._score_patterns(decoded_payload_text, self.ADMIN_PROBE_PATTERNS)

        # Encoding and binary pattern features
        features['has_url_encoding'] = self._has_suspicious_url_encoding(
            f"{url_text} {model_body.lower()}",
            {
                'sql_injection_score': features['sql_injection_score'],
                'xss_score': features['xss_score'],
                'command_injection_score': features['command_injection_score'],
                'path_traversal_score': features['path_traversal_score'],
                'sensitive_file_score': features['sensitive_file_score'],
                'admin_probe_score': features['admin_probe_score'],
            },
        )
        features['has_double_encoding'] = 1 if '%25' in decoded_text else 0
        features['has_directory_traversal'] = 1 if features['path_traversal_score'] > 0 else 0
        features['has_script_tag'] = 1 if features['xss_score'] > 0 else 0
        features['has_command_injection'] = 1 if features['command_injection_score'] > 0 else 0
        features['has_sensitive_file_access'] = 1 if features['sensitive_file_score'] > 0 else 0
        features['attack_signature_score'] = self._score_patterns(decoded_text, self.ATTACK_SIGNATURES)

        # Time features
        if timestamp:
            try:
                if isinstance(timestamp, str):
                    dt = pd.to_datetime(timestamp)
                else:
                    dt = timestamp
                features['hour'] = dt.hour
                features['day_of_week'] = dt.dayofweek
                features['is_business_hours'] = 1 if (9 <= dt.hour <= 17) else 0
                features['is_night_time'] = 1 if (dt.hour >= 22 or dt.hour <= 5) else 0
            except:
                features['hour'] = 0
                features['day_of_week'] = 0
                features['is_business_hours'] = 0
                features['is_night_time'] = 0
        else:
            features['hour'] = 0
            features['day_of_week'] = 0
            features['is_business_hours'] = 0
            features['is_night_time'] = 0

        return features

    def is_obvious_attack(self, data: Dict[str, Any]) -> bool:
        """Fast high-confidence guard for scanner traffic and common payloads."""
        path, query = self._normalize_path_query(
            str(data.get("path", "")),
            str(data.get("query", "")),
        )
        body = str(data.get("body", ""))
        headers = self._parse_headers(data.get("headers", {}))
        header_text = self._headers_to_text(headers)
        user_agent = self._get_header(headers, "User-Agent").lower()

        if "zaproxy" in user_agent or "owasp zap" in user_agent or user_agent.strip() == "zap":
            return True

        raw_text = " ".join([path, query, body, header_text]).lower()
        decoded_once = unquote(raw_text)
        decoded_twice = unquote(decoded_once)

        return any(sig in decoded_twice for sig in self.ATTACK_SIGNATURES)

    def is_known_benign_ojs_request(self, data: Dict[str, Any]) -> bool:
        """Recognize noisy but normal OJS AJAX/API routes after attack checks pass."""
        path, query = self._normalize_path_query(
            str(data.get("path", "")),
            str(data.get("query", "")),
        )
        body = self._normalize_redacted_body(str(data.get("body", "")))
        decoded_payload = unquote(unquote(" ".join([path, query, body]).lower()))

        attack_pattern_score = sum(
            self._score_patterns(decoded_payload, patterns)
            for patterns in [
                self.SQL_PATTERNS,
                self.XSS_PATTERNS,
                self.COMMAND_PATTERNS,
                self.TRAVERSAL_PATTERNS,
                self.SENSITIVE_FILE_PATTERNS,
                self.ADMIN_PROBE_PATTERNS,
            ]
        )
        if attack_pattern_score > 0:
            return False

        decoded_path = unquote(path.lower())
        if "/api/v1/_submissions" in decoded_path or "/api/v1/submissions" in decoded_path:
            allowed_keys = {"status", "status[]", "assignedTo", "searchPhrase", "count", "offset", "_"}
            query_keys = {key for key, _ in parse_qsl(query, keep_blank_values=True)}
            return bool(query_keys) and query_keys.issubset(allowed_keys)

        if str(data.get("method", "GET")).upper() == "GET":
            route = self._ojs_route_without_context(decoded_path)
            public_exact_routes = {
                "",
                "index",
                "about",
                "search",
                "issue/current",
                "issue/archive",
                "catalog/category",
                "information/readers",
                "information/authors",
                "information/librarians",
                "login",
                "user/register",
                "user/lostPassword",
            }
            if route in public_exact_routes:
                return True
            if route.startswith("about/"):
                return True
            if route.startswith("search/"):
                return True
            if route.startswith("issue/archive/"):
                return True
            if route.startswith("article/view/") or route.startswith("article/download/"):
                route_parts = route.split("/")
                return len(route_parts) >= 3 and all(part.isdigit() for part in route_parts[2:])

        return False

    def _ojs_route_without_context(self, decoded_path: str) -> str:
        parts = [part for part in decoded_path.strip("/").split("/") if part]
        if not parts:
            return ""

        if parts[0] == "index.php":
            return "/".join(parts[2:]) if len(parts) >= 2 else ""

        return "/".join(parts[1:]) if len(parts) >= 2 else parts[0]

    def _normalize_path_query(self, path: str, query: str) -> tuple[str, str]:
        """Split query out of mirrored X-Original-Uri values when needed."""
        if "?" not in path:
            return path, query

        parsed = urlsplit(path)
        clean_path = parsed.path or path

        if not parsed.query:
            return clean_path, query
        if not query:
            return clean_path, parsed.query
        if parsed.query in query:
            return clean_path, query
        return clean_path, f"{query}&{parsed.query}"

    def _parse_headers(self, headers) -> Dict[str, str]:
        """Parse headers from string or dict format."""
        if isinstance(headers, dict):
            return headers
        
        if isinstance(headers, str):
            if not headers or headers == '{}':
                return {}
            try:
                return json.loads(headers)
            except:
                return {}
        
        return {}

    def _get_header(self, headers: Dict[str, str], name: str) -> str:
        for key, value in headers.items():
            if str(key).lower() == name.lower():
                return str(value)
        return ""

    def _headers_to_text(self, headers: Dict[str, str]) -> str:
        return " ".join(f"{k}: {v}" for k, v in headers.items())

    def _filter_model_headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        filtered = {}
        for key, value in headers.items():
            key_text = str(key)
            key_lower = key_text.lower()
            if key_lower in self.PROXY_HEADER_NAMES:
                continue
            if key_lower == "host" and str(value).startswith("traffic-extractor-local"):
                continue
            filtered[key_text] = str(value)
        return filtered

    def _score_patterns(self, text: str, patterns: list[str]) -> int:
        return sum(1 for pattern in patterns if pattern.lower() in text)

    def _normalize_redacted_body(self, body: str) -> str:
        return re.sub(r"\*{3}REDACTED\*{3}", "redacted", body, flags=re.IGNORECASE)

    def _has_suspicious_url_encoding(self, encoded_text: str, pattern_scores: dict[str, int]) -> int:
        """Treat benign form encoding as normal, but keep encoded attack payloads suspicious."""
        if "%" not in encoded_text:
            return 0

        encoded_lower = encoded_text.lower()
        if any(token in encoded_lower for token in self.SUSPICIOUS_ENCODED_TOKENS):
            return 1

        attack_score_keys = [
            'sql_injection_score',
            'xss_score',
            'command_injection_score',
            'path_traversal_score',
            'sensitive_file_score',
            'admin_probe_score',
        ]
        return 1 if any(pattern_scores.get(key, 0) > 0 for key in attack_score_keys) else 0

    def _encode_method(self, method: str) -> int:
        methods = {
            "GET": 0,
            "POST": 1,
            "PUT": 2,
            "DELETE": 3,
            "PATCH": 4,
            "HEAD": 5,
            "OPTIONS": 6,
        }
        return methods.get(method.upper(), 7)

    def _check_suspicious_headers(self, headers: Dict[str, str]) -> int:
        """Check for suspicious patterns in headers."""
        suspicious_count = 0
        user_agent = self._get_header(headers, 'User-Agent').lower()
        
        if any(tool in user_agent for tool in self.SUSPICIOUS_TOOLS):
            suspicious_count += 1
        
        return suspicious_count

    @staticmethod
    def get_feature_names():
        """Return the raw HTTP feature schema used by the v0.2 model."""
        return [
            'method_encoded',
            'path_length', 'path_depth', 'path_special_chars', 'path_encoded_chars',
            'query_length', 'query_param_count',
            'query_special_chars', 'suspicious_path',
            'header_count', 'user_agent_length', 'suspicious_headers',
            'body_length', 'body_contains_code', 'body_special_chars_ratio',
            'sql_injection_score', 'xss_score', 'command_injection_score',
            'path_traversal_score', 'sensitive_file_score', 'admin_probe_score',
            'has_url_encoding', 'has_double_encoding', 'has_directory_traversal',
            'has_script_tag', 'has_command_injection', 'has_sensitive_file_access',
            'attack_signature_score',
            'hour', 'day_of_week', 'is_business_hours', 'is_night_time',
        ]
