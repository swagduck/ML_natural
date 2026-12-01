# Third-Party Licenses

This project's own source code is licensed under the [MIT License](LICENSE). Below is the complete inventory of third-party **npm production dependencies** (across `shared`, `server`, and `web`) and **Python runtime & ML dependencies** (direct and transitive), generated from `package-lock.json` and installed Python package metadata.

## License Compliance Summary

- **npm production packages audited:** 135
- **Python runtime + ML packages audited:** 72
- **Copyleft (`GPL`, `LGPL`, `AGPL`) packages found:** **0**
- **Unresolved `UNKNOWN` licenses:** **0**
- **Wheel metadata notes (verified upstream):**
  - `gribberish==0.30.3` omits the `License` field in PyPI wheel metadata; verified **MIT** in upstream repository `mpiannucci/gribberish`.
  - `icechunk==1.1.21` omits the `License` field in PyPI wheel metadata; verified **Apache-2.0** in its bundled `icechunk-1.1.21.dist-info/licenses/LICENSE` file and upstream repository `earth-mover/icechunk`.

---

## npm Production Dependencies

| Package | Version | License |
| --- | --- | --- |
| `@babel/runtime` | `7.29.16` | MIT |
| `@fastify/accept-negotiator` | `2.1.2` | MIT |
| `@fastify/ajv-compiler` | `4.0.8` | MIT |
| `@fastify/compress` | `9.3.1` | MIT |
| `@fastify/cors` | `11.4.3` | MIT |
| `@fastify/deepmerge` | `3.2.4` | MIT |
| `@fastify/error` | `4.3.0` | MIT |
| `@fastify/fast-json-stringify-compiler` | `5.2.0` | MIT |
| `@fastify/forwarded` | `3.1.2` | MIT |
| `@fastify/merge-json-schemas` | `0.2.2` | MIT |
| `@fastify/proxy-addr` | `5.1.3` | MIT |
| `@fastify/rate-limit` | `11.3.0` | MIT |
| `@fastify/send` | `4.2.1` | MIT |
| `@fastify/static` | `11.0.0` | MIT |
| `@isaacs/nonrecursive-glob-match` | `1.1.0` | BlueOak-1.0.0 |
| `@lukeed/ms` | `2.0.2` | MIT |
| `@mongodb-js/saslprep` | `1.6.3` | MIT |
| `@pinojs/redact` | `0.4.0` | MIT |
| `@turf/boolean-point-in-polygon` | `7.4.0` | MIT |
| `@turf/helpers` | `7.4.0` | MIT |
| `@turf/invariant` | `7.4.0` | MIT |
| `@tweenjs/tween.js` | `25.0.0` | MIT |
| `@types/geojson` | `7946.0.16` | MIT |
| `@types/trusted-types` | `2.0.7` | MIT |
| `@types/webidl-conversions` | `7.0.3` | MIT |
| `@types/whatwg-url` | `13.0.0` | MIT |
| `abstract-logging` | `2.0.1` | MIT |
| `accessor-fn` | `1.5.3` | MIT |
| `ajv` | `8.20.0` | MIT |
| `ajv-formats` | `3.0.1` | MIT |
| `atomic-sleep` | `1.0.0` | MIT |
| `avvio` | `9.3.1` | MIT |
| `balanced-match` | `4.0.4` | MIT |
| `brace-expansion` | `5.1.0` | MIT |
| `bson` | `7.3.4` | Apache-2.0 |
| `content-disposition` | `3.1.0` | MIT |
| `cookie` | `2.0.2` | MIT |
| `d3-array` | `3.2.5` | ISC |
| `d3-color` | `3.1.1` | ISC |
| `d3-delaunay` | `6.0.6` | ISC |
| `d3-format` | `3.1.3` | ISC |
| `d3-geo` | `3.1.2` | ISC |
| `d3-geo-voronoi` | `2.1.0` | ISC |
| `d3-interpolate` | `3.0.2` | ISC |
| `d3-octree` | `1.1.0` | MIT |
| `d3-scale` | `4.0.3` | ISC |
| `d3-scale-chromatic` | `3.1.1` | ISC |
| `d3-selection` | `3.0.1` | ISC |
| `d3-time` | `3.1.1` | ISC |
| `d3-time-format` | `4.1.1` | ISC |
| `d3-tricontour` | `1.1.0` | ISC |
| `data-bind-mapper` | `1.0.3` | MIT |
| `delaunator` | `5.1.0` | ISC |
| `depd` | `2.0.0` | MIT |
| `dequal` | `2.0.3` | MIT |
| `dompurify` | `3.5.0` | (MPL-2.0 OR Apache-2.0) |
| `dotenv` | `18.0.10` | BSD-2-Clause |
| `earcut` | `3.2.4` | ISC |
| `escape-html` | `1.0.3` | MIT |
| `fast-decode-uri-component` | `1.0.1` | MIT |
| `fast-deep-equal` | `3.1.3` | MIT |
| `fast-json-stringify` | `7.3.11` | MIT |
| `fast-querystring` | `1.1.2` | MIT |
| `fast-uri` | `3.1.9` | BSD-3-Clause |
| `fast-uri` | `4.2.4` | BSD-3-Clause |
| `fastify` | `5.12.8` | MIT |
| `fastify-plugin` | `6.0.1` | MIT |
| `fastq` | `1.20.3` | ISC |
| `find-my-way` | `9.10.2` | MIT |
| `float-tooltip` | `1.8.1` | MIT |
| `frame-ticker` | `1.0.3` | MIT |
| `glob` | `14.0.7` | BlueOak-1.0.0 |
| `globe.gl` | `2.46.2` | MIT |
| `h3-js` | `4.5.0` | Apache-2.0 |
| `http-errors` | `2.0.1` | MIT |
| `index-array-by` | `1.4.2` | MIT |
| `inherits` | `2.0.4` | ISC |
| `internmap` | `2.0.3` | ISC |
| `ip-address` | `10.7.7` | MIT |
| `ipaddr.js` | `2.5.0` | MIT |
| `json-schema-ref-resolver` | `3.0.1` | MIT |
| `json-schema-traverse` | `1.0.0` | MIT |
| `kapsule` | `1.16.3` | MIT |
| `light-my-request` | `6.8.1` | BSD-3-Clause |
| `lodash-es` | `4.18.1` | MIT |
| `lru-cache` | `11.5.4` | BlueOak-1.0.0 |
| `memory-pager` | `1.5.0` | MIT |
| `mime` | `3.0.0` | MIT |
| `mime-db` | `1.54.0` | MIT |
| `minimatch` | `11.0.9` | BlueOak-1.0.0 |
| `minipass` | `7.1.3` | BlueOak-1.0.0 |
| `mongodb` | `7.9.1` | Apache-2.0 |
| `mongodb-connection-string-url` | `7.0.3` | Apache-2.0 |
| `on-exit-leak-free` | `2.1.2` | MIT |
| `path-scurry` | `3.0.3` | BlueOak-1.0.0 |
| `pino` | `10.4.0` | MIT |
| `pino-abstract-transport` | `3.0.0` | MIT |
| `pino-std-serializers` | `7.1.0` | MIT |
| `point-in-polygon-hao` | `1.2.4` | MIT |
| `polished` | `4.3.1` | MIT |
| `preact` | `11.2.0` | MIT |
| `process-warning` | `5.1.1` | MIT |
| `punycode` | `2.3.1` | MIT |
| `quick-format-unescaped` | `4.0.4` | MIT |
| `real-require` | `1.0.0` | MIT |
| `require-from-string` | `2.0.2` | MIT |
| `ret` | `0.5.1` | MIT |
| `reusify` | `1.1.0` | MIT |
| `rfdc` | `1.4.1` | MIT |
| `robust-predicates` | `3.0.3` | Unlicense |
| `safe-regex2` | `5.1.2` | MIT |
| `safe-stable-stringify` | `2.5.0` | MIT |
| `secure-json-parse` | `4.1.1` | BSD-3-Clause |
| `semver` | `7.8.6` | ISC |
| `set-cookie-parser` | `3.2.3` | MIT |
| `setprototypeof` | `1.2.0` | ISC |
| `simplesignal` | `2.1.7` | MIT |
| `sonic-boom` | `4.2.1` | MIT |
| `sparse-bitfield` | `3.0.3` | MIT |
| `split2` | `4.2.0` | ISC |
| `statuses` | `2.0.2` | MIT |
| `thread-stream` | `4.2.1` | MIT |
| `three` | `0.187.0` | MIT |
| `three-conic-polygon-geometry` | `2.1.5` | MIT |
| `three-geojson-geometry` | `2.1.2` | MIT |
| `three-globe` | `2.45.6` | MIT |
| `three-render-objects` | `1.46.0` | MIT |
| `three-slippy-map-globe` | `1.0.6` | MIT |
| `tinycolor2` | `1.6.0` | MIT |
| `toad-cache` | `3.7.4` | MIT |
| `toidentifier` | `1.0.1` | MIT |
| `tr46` | `6.0.0` | MIT |
| `tslib` | `2.9.1` | 0BSD |
| `webidl-conversions` | `8.0.1` | BSD-2-Clause |
| `whatwg-url` | `15.1.0` | MIT |

---

## Python Dependencies (Pipeline Runtime & ML Training)

| Package | Version | License |
| --- | --- | --- |
| `aiohappyeyeballs` | `2.7.1` | PSF-2.0 |
| `aiohttp` | `3.14.5` | Apache-2.0 AND MIT |
| `aiosignal` | `1.4.0` | Apache 2.0 |
| `attrs` | `26.1.0` | MIT |
| `certifi` | `2026.10.23` | MPL-2.0 |
| `cffi` | `2.1.1` | MIT-0 |
| `charset-normalizer` | `3.5.2` | MIT |
| `colorama` | `0.4.6` | BSD License |
| `cryptography` | `50.0.2` | Apache-2.0 OR BSD-3-Clause |
| `decorator` | `5.3.1` | BSD-2-Clause |
| `dnspython` | `2.9.2` | ISC |
| `donfig` | `0.8.1.post1` | MIT |
| `filelock` | `4.2.8` | MIT |
| `frozenlist` | `1.8.0` | Apache-2.0 |
| `fsspec` | `2026.9.0` | BSD-3-Clause |
| `gcsfs` | `2026.10.1` | BSD-3-Clause |
| `google-api-core` | `2.44.0` | Apache 2.0 |
| `google-auth` | `2.63.1` | Apache 2.0 |
| `google-auth-oauthlib` | `1.5.0` | Apache 2.0 |
| `google-cloud-core` | `2.8.0` | Apache 2.0 |
| `google-cloud-storage` | `3.17.2` | Apache-2.0 |
| `google-cloud-storage-control` | `1.17.0` | Apache-2.0 |
| `google-crc32c` | `1.9.0` | Apache-2.0 |
| `google-resumable-media` | `2.11.0` | Apache 2.0 |
| `googleapis-common-protos` | `1.76.0` | Apache-2.0 |
| `gribberish` | `0.30.3` | MIT (verified in upstream repo mpiannucci/gribberish; omitted in wheel METADATA) |
| `grpc-google-iam-v1` | `0.14.6` | Apache 2.0 |
| `grpcio` | `1.86.0` | Apache-2.0 |
| `icechunk` | `1.1.21` | Apache-2.0 (verified in dist-info/licenses/LICENSE & earth-mover/icechunk; omitted in wheel METADATA) |
| `idna` | `3.20` | BSD-3-Clause |
| `iniconfig` | `2.3.1` | MIT |
| `Jinja2` | `3.1.6` | BSD License |
| `lightgbm` | `4.7.0` | MIT |
| `MarkupSafe` | `3.0.4` | BSD-3-Clause |
| `mpmath` | `1.3.0` | BSD |
| `multidict` | `7.2.1` | Apache-2.0 |
| `narwhals` | `2.28.0` | MIT |
| `networkx` | `3.6.1` | BSD-3-Clause |
| `numcodecs` | `0.16.6` | MIT |
| `numpy` | `2.4.6` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `oauthlib` | `4.0.1` | BSD-3-Clause |
| `opentelemetry-api` | `1.45.2` | Apache-2.0 |
| `packaging` | `26.3` | Apache-2.0 OR BSD-2-Clause |
| `pandas` | `3.1.2` | BSD-3-Clause |
| `pillow` | `13.0.0` | MIT-CMU |
| `pluggy` | `1.7.0` | MIT |
| `propcache` | `0.5.4` | Apache-2.0 |
| `proto-plus` | `1.29.0` | Apache 2.0 |
| `protobuf` | `7.36.2` | 3-Clause BSD License |
| `pyasn1` | `0.6.5` | BSD-2-Clause |
| `pyasn1_modules` | `0.4.2` | BSD |
| `pycparser` | `3.12` | BSD-3-Clause |
| `Pygments` | `2.21.0` | BSD-2-Clause |
| `pymongo` | `4.20.2` | Apache-2.0 |
| `pytest` | `9.1.1` | MIT |
| `python-dateutil` | `3.0.0` | Dual License |
| `python-dotenv` | `1.2.4` | BSD-3-Clause |
| `PyYAML` | `6.0.4` | MIT |
| `requests` | `2.34.2` | Apache-2.0 |
| `requests-oauthlib` | `2.0.0` | ISC |
| `scipy` | `1.17.1` | BSD License |
| `setuptools` | `84.2.1` | MIT |
| `six` | `1.17.0` | MIT |
| `sympy` | `1.14.0` | BSD |
| `tomli` | `2.5.0` | MIT |
| `torch` | `2.14.1+cu126` | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| `typing_extensions` | `4.16.0` | PSF-2.0 |
| `tzdata` | `2026.5` | Apache-2.0 |
| `urllib3` | `2.8.0` | MIT |
| `xarray` | `2026.9.0` | Apache-2.0 |
| `yarl` | `1.25.1` | Apache-2.0 |
| `zarr` | `3.1.6` | MIT |
