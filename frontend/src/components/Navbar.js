import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import './Navbar.css';

const Navbar = () => {
  const location = useLocation();

  const isActive = (path) => location.pathname === path;

  return (
    <nav className="navbar">
      <div className="container navbar-content">
        <Link to="/" className="navbar-brand">
          <span className="brand-icon">🤟</span>
          <span className="brand-text">ISL Translator</span>
        </Link>

        <div className="navbar-links">
          <Link
            to="/sign-to-text"
            className={`nav-link ${isActive('/sign-to-text') ? 'active' : ''}`}
          >
            ✋ Sign → Text
          </Link>
          <Link
            to="/text-to-sign"
            className={`nav-link ${isActive('/text-to-sign') ? 'active' : ''}`}
          >
            📝 Text → Sign
          </Link>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;
