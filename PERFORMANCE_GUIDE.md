# Performance and Stability Guide

## 🚀 Quick Start with Validation

The easiest way to start the application with automatic validation:

```bash
./start.sh
```

This script will:
1. ✅ Check for `.env` configuration file
2. ✅ Validate all required environment variables
3. ✅ Run health checks
4. ✅ Start the application

## 📊 Performance Optimizations

### 1. Memory Management

The application now includes automatic memory management:

- **Automatic Cache Cleanup**: Runs every hour (configurable)
- **Conversation History Limits**: Max 20 messages per user
- **Content Size Validation**: 3MB limit per message
- **Inactive Session Cleanup**: Removes sessions older than 24 hours

**Configuration:**
```bash
# In .env file
URL_CACHE_SIZE=100                    # Max cached URLs
MAX_CONVERSATION_HISTORY=20           # Max messages per user
CACHE_CLEANUP_INTERVAL=3600           # Cleanup every hour
MAX_CONTENT_LENGTH=3145728            # 3MB max content
```

### 2. Connection Management

Optimized connection handling for better stability:

- **Request Timeouts**: 30 seconds default
- **Automatic Retries**: 3 attempts with exponential backoff
- **Connection Pooling**: Max 10 concurrent connections

**Configuration:**
```bash
# In .env file
DEFAULT_TIMEOUT=30                    # Request timeout (seconds)
MAX_RETRIES=3                         # Retry attempts
RETRY_DELAY=2                         # Initial retry delay (seconds)
CONNECTION_POOL_SIZE=10               # Max concurrent connections
```

### 3. Response Time Optimization

Improved streaming performance:

- **Faster Streaming**: 5-character chunks (vs 1-character)
- **Reduced Latency**: 5ms delay between chunks (vs 10ms)
- **Smart Caching**: Hash-based URL caching with 6-hour TTL

**Expected Performance:**
- **Warm Cache**: < 1 second response time
- **Cold Cache**: 1-3 seconds initial response
- **Streaming**: ~200 chars/second display speed

## 🏥 Health Monitoring

### Check Application Health

Run the health monitor to get current system status:

```bash
python health_monitor.py
```

**Health Metrics Tracked:**
- CPU Usage
- Memory Usage
- Disk Space
- Request Count
- Error Rate
- Average Response Time

**Health Status:**
- ✅ **Healthy**: All metrics within normal range
- ⚠️ **Degraded**: One or more issues detected:
  - CPU > 90%
  - Memory > 90%
  - Disk > 95%
  - Error rate > 10%
  - Avg response time > 10s

### Continuous Monitoring

For production deployments, consider:

```bash
# Run health check every 5 minutes
*/5 * * * * cd /path/to/app && python health_monitor.py >> health.log 2>&1
```

## 🔧 Configuration Validation

### Validate Before Starting

Always validate configuration before deployment:

```bash
python config_validator.py
```

**Checks Performed:**
- ✅ Required environment variables (OPENAI_API_KEY)
- ⚠️ Optional variables (OAuth, Analytics)
- ✅ API key format validation
- ✅ Directory structure

**Example Output:**
```
✅ Configuration validation passed!

⚠️ Optional environment variable 'OAUTH_GOOGLE_CLIENT_ID' is not set
⚠️ Optional environment variable 'LITERAL_API_KEY' is not set
```

## 📈 Tuning for Different Workloads

### High-Traffic Scenarios

For deployments expecting many concurrent users:

```bash
# .env configuration
CONNECTION_POOL_SIZE=20               # Increase concurrent connections
URL_CACHE_SIZE=200                    # Larger cache for frequent URLs
MAX_RETRIES=5                         # More retry attempts
DEFAULT_TIMEOUT=45                    # Longer timeout for busy APIs
```

### Memory-Constrained Environments

For systems with limited RAM (< 8GB):

```bash
# .env configuration
URL_CACHE_SIZE=50                     # Smaller cache
MAX_CONVERSATION_HISTORY=10           # Fewer messages stored
CACHE_CLEANUP_INTERVAL=1800           # More frequent cleanup (30 min)
MAX_CONTENT_LENGTH=1048576            # 1MB max content
```

### Low-Latency Requirements

For fastest possible response times:

```bash
# .env configuration
DEFAULT_TIMEOUT=15                    # Faster timeout
URL_CACHE_SIZE=200                    # Larger cache
CACHE_CLEANUP_INTERVAL=7200           # Less frequent cleanup
```

## 🐛 Troubleshooting Common Issues

### Issue: High Memory Usage

**Symptoms:**
- Application slows down over time
- System memory > 90%
- Out of memory errors

**Solutions:**
1. Reduce cache sizes:
   ```bash
   URL_CACHE_SIZE=50
   MAX_CONVERSATION_HISTORY=10
   ```

2. Increase cleanup frequency:
   ```bash
   CACHE_CLEANUP_INTERVAL=1800  # Every 30 minutes
   ```

3. Monitor with health check:
   ```bash
   python health_monitor.py
   ```

### Issue: Slow Response Times

**Symptoms:**
- Responses take > 5 seconds
- Users experience lag

**Solutions:**
1. Check health status for resource constraints
2. Increase connection pool:
   ```bash
   CONNECTION_POOL_SIZE=15
   ```

3. Use faster model:
   - Switch from `gpt-4o` to `gpt-4o-mini` in settings

4. Monitor network latency to OpenAI API

### Issue: Frequent Errors

**Symptoms:**
- Many error messages in logs
- Users see error responses

**Solutions:**
1. Validate configuration:
   ```bash
   python config_validator.py
   ```

2. Check API key validity:
   - Ensure OPENAI_API_KEY is correct
   - Verify API quota/credits

3. Increase retry attempts:
   ```bash
   MAX_RETRIES=5
   RETRY_DELAY=3
   ```

4. Check network connectivity

### Issue: Application Won't Start

**Symptoms:**
- Start script fails
- Configuration errors

**Solutions:**
1. Validate configuration:
   ```bash
   python config_validator.py
   ```

2. Check `.env` file exists:
   ```bash
   ls -la .env
   ```

3. Verify dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```

4. Check Python version:
   ```bash
   python --version  # Should be 3.11+
   ```

## 📊 Performance Benchmarks

### Typical Performance Metrics

**Optimal Configuration (16GB RAM, good network):**
- Response Time (cached): < 1s
- Response Time (uncached): 1-3s
- Requests/minute: 20-30
- Error Rate: < 1%
- Memory Usage: 2-4GB
- CPU Usage: 10-30%

**Degraded Performance Indicators:**
- Response Time > 10s
- Error Rate > 10%
- Memory Usage > 90%
- CPU Usage > 90%

### Load Testing

For production deployments, test with:

```bash
# Simulate 10 concurrent users
ab -n 100 -c 10 http://localhost:8000/

# Monitor during load test
watch -n 1 'python health_monitor.py'
```

## 🔒 Security Best Practices

### Environment Variables

Never commit `.env` file:
```bash
# Add to .gitignore
echo ".env" >> .gitignore
```

### API Key Rotation

Regularly rotate API keys:
1. Generate new OpenAI API key
2. Update `.env` file
3. Restart application with `./start.sh`

### Resource Limits

Set system resource limits to prevent abuse:

```bash
# In systemd service file
[Service]
MemoryLimit=8G
CPUQuota=200%
TimeoutStartSec=60
```

## 🚀 Production Deployment Checklist

- [ ] Configuration validated (`python config_validator.py`)
- [ ] All required API keys set in `.env`
- [ ] Health monitoring configured
- [ ] Resource limits tuned for workload
- [ ] Logging configured (file rotation, etc.)
- [ ] Backup strategy for conversation data
- [ ] Monitoring/alerting set up
- [ ] SSL/TLS certificates configured (if public)
- [ ] Rate limiting configured (if needed)
- [ ] Docker deployment tested

## 📞 Support and Monitoring

### Logging

Enhanced logging is now available:

```bash
# View live logs
tail -f chatbot.log

# Search for errors
grep ERROR chatbot.log

# Monitor cache cleanup
grep "Cache cleanup" chatbot.log
```

### Metrics Collection

For advanced monitoring, integrate with:
- **Prometheus**: Metrics collection
- **Grafana**: Visualization
- **ELK Stack**: Log aggregation
- **Sentry**: Error tracking

### Health Check Endpoint

The health monitor can be integrated with:
- Kubernetes liveness probes
- Docker healthchecks
- Load balancer health checks
- Monitoring systems

## 🎯 Optimization Roadmap

**Implemented:**
- ✅ Automatic cache management
- ✅ Memory limits and cleanup
- ✅ Retry logic with exponential backoff
- ✅ Connection pooling
- ✅ Health monitoring
- ✅ Configuration validation
- ✅ Graceful shutdown
- ✅ Enhanced logging

**Future Enhancements:**
- 🔄 Redis-based distributed caching
- 🔄 Database connection pooling
- 🔄 Message queue for async processing
- 🔄 Horizontal scaling support
- 🔄 Prometheus metrics export
- 🔄 Rate limiting per user
- 🔄 Advanced circuit breaker patterns
- 🔄 WebSocket support for real-time updates

## 💡 Best Practices

1. **Always validate configuration before deployment**
   ```bash
   python config_validator.py
   ```

2. **Monitor health regularly in production**
   ```bash
   python health_monitor.py
   ```

3. **Use the startup script for consistent launches**
   ```bash
   ./start.sh
   ```

4. **Tune configuration based on workload**
   - High traffic → increase pools and cache
   - Limited RAM → reduce cache sizes
   - Low latency → optimize timeouts

5. **Monitor logs for performance issues**
   - Watch for repeated retries
   - Check cache cleanup frequency
   - Monitor error rates

6. **Keep dependencies updated**
   ```bash
   pip install -r requirements.txt --upgrade
   ```

---

For detailed technical information, see [STABILITY_IMPROVEMENTS.md](STABILITY_IMPROVEMENTS.md).
