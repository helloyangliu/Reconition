// app.js
App({
  globalData: {
    // 服务器地址 - 修改为你的服务器地址
    // 本地测试: http://localhost:5000
    // 部署后: http://your-domain.com 或 https://your-domain.com
    serverUrl: 'http://localhost:5000',

    // 图片上传接口
    predictUrl: '/predict',

    // 产地识别接口
    predictOriginUrl: '/predict_origin'
  },

  onLaunch() {
    // 展示本地存储能力
    const logs = wx.getStorageSync('logs') || []
    logs.unshift(Date.now())
    wx.setStorageSync('logs', logs)

    console.log('小程序启动成功')
  },

  // 显示提示信息
  showToast(title, icon = 'none') {
    wx.showToast({
      title: title,
      icon: icon,
      duration: 2000
    })
  },

  // 显示加载中
  showLoading(title = '加载中...') {
    wx.showLoading({
      title: title,
      mask: true
    })
  },

  // 隐藏加载
  hideLoading() {
    wx.hideLoading()
  }
})
