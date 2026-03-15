# Contributing to PPE Safety Monitor

Thank you for your interest in contributing! We welcome all contributions.

## How to Contribute

1. **Report Bugs**
   - Use GitHub Issues to report bugs
   - Include steps to reproduce
   - Specify your Python version and OS
   - Attach any relevant logs

2. **Suggest Features**
   - Open an Issue with the "enhancement" label
   - Describe the use case
   - Explain why this feature would be valuable

3. **Submit Code Changes**
   - Fork the repository
   - Create a feature branch: `git checkout -b feature/your-feature`
   - Make your changes
   - Test thoroughly
   - Commit: `git commit -am "Add your feature"`
   - Push: `git push origin feature/your-feature`
   - Open a Pull Request

## Development Setup

```bash
# Clone repository
git clone https://github.com/yourusername/ppe-detection.git
cd ppe-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Install development tools
pip install pytest black flake8
```

## Code Style

- Follow PEP 8
- Use meaningful variable names
- Add docstrings to functions
- Keep functions focused and small

```python
def process_frame(frame):
    """
    Process a single video frame for detection.
    
    Args:
        frame (numpy.ndarray): Input frame from video
        
    Returns:
        tuple: (detections, frame_with_boxes)
    """
    pass
```

## Testing

Before submitting:

```bash
# Run tests
pytest

# Check code style
flake8 *.py utils/

# Format code
black *.py utils/
```

## Areas for Contribution

- [ ] Face recognition integration improvements
- [ ] Zone-based violation tracking
- [ ] Predictive analytics
- [ ] Mobile app interface
- [ ] Database backend (PostgreSQL/MongoDB)
- [ ] Docker containerization
- [ ] Kubernetes deployment configs
- [ ] Performance optimizations
- [ ] Documentation improvements
- [ ] Unit test coverage

## Pull Request Process

1. Update README.md if needed
2. Update requirements.txt if adding dependencies
3. Add tests for new features
4. Ensure tests pass
5. Request review from maintainers

## Code of Conduct

- Be respectful and inclusive
- Welcome diverse perspectives
- Focus on constructive feedback
- Report issues to maintainers

## Questions?

Feel free to open an Issue or reach out to the maintainers.

Thank you for contributing! 🙏
