# errors

## Overview

Failures of the services, alike for every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [api.py](./api.py) | `ApiError`: base of the others. |
| [authentication.py](./authentication.py) | `AuthenticationError`: missing, wrong or insufficient credentials. |
| [rate_limit.py](./rate_limit.py) | `RateLimitError`: too many requests, or a used up quota. |
| [request.py](./request.py) | `RequestError`: a request the service refuses as it is. |
| [service.py](./service.py) | `ServiceError`: a service that failed or was not reached. |
| [status_code.py](./status_code.py) | Chooses the error of an HTTP status code. |
